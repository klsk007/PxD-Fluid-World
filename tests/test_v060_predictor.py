"""Online-only learning, residual rejection, and MAC compatibility."""

import pytest
import torch

from pxd_fluid_world.geometry import make_cavity_domain, make_cylinder_domain, make_tube_domain
from pxd_fluid_world.insitu_predictor import (
    InSituPredictorConfig,
    InSituVelocityPressurePredictor,
    ResidualSafeguard,
)


def test_guard_requires_both_finite_residuals_and_finite_fields():
    guard = ResidualSafeguard()
    assert guard.accepts((0.98, 1e-11), (1, 0))
    assert not guard.accepts((0.981, 0), (1, 0))
    assert not guard.accepts((0.1, 2e-11), (1, 0))
    assert not guard.accepts((0.1, float("nan")), (1, 0))
    assert not guard.accepts((0.1, 0), (float("inf"), 0))
    grid = make_cylinder_domain(16, 8)
    prev = grid.zeros(dtype=torch.double), torch.ones(16, 8, dtype=torch.double)

    def residual(u, p):
        return p[grid.fluid_mask].abs().amax(), grid.divergence(u).abs().amax()

    # Corrupt momentum alone, continuity alone, or a masked pressure that
    # the residual itself cannot see. Fallback must return the baseline intact.
    broken = grid.zeros(dtype=torch.double)
    broken[0][2, 3] = 1
    clean = torch.zeros_like(prev[1])
    hidden = clean.masked_fill(~grid.fluid_mask, float("nan"))
    for guess in [(prev[0], prev[1] * 2), (broken, clean), (prev[0], hidden)]:
        selected, accepted = guard.select(guess, prev, residual)
        assert not accepted and selected is prev


@torch.inference_mode()
def test_causal_replay_learns_a_damped_solenoidal_mode():
    grid = make_cavity_domain(12, 10)
    cfg = InSituPredictorConfig(capacity=6)
    predictor = InSituVelocityPressurePredictor(grid, cfg)
    assert not predictor.buffer
    assert sum(p.numel() for p in predictor.model.parameters()) < 15_000
    assert all(p.dtype == torch.float32 for p in predictor.model.parameters())

    def state(step):
        x = torch.arange(13, dtype=torch.double) * torch.pi / 12
        y = torch.arange(11, dtype=torch.double) * torch.pi / 10
        psi = x.sin()[:, None] * y.sin() * (0.1 * 0.9**step)
        mac = grid.enforce_bc((psi.diff(dim=1) / grid.dy, -psi.diff(dim=0) / grid.dx))
        return mac, psi[1:, 1:]

    def residual(u, p):
        a, b = (*u, p), (*target[0], target[1])
        return max((s - t).abs().max() for s, t in zip(a, b)), grid.divergence(u).abs().max()

    losses = []
    for t in range(36):
        prev, target = state(t), state(t + 1)
        guess, record = predictor.predict(prev, residual)
        assert predictor.steps == t
        assert record.attempted == record.accepted == (t >= cfg.warmup_steps)
        assert grid.divergence(guess[0]).abs().max() < 1e-11
        assert record.loss is None
        assert predictor.observe(target) is record
        assert record.infer_ms > 0 and record.train_ms > 0
        assert (record.safeguard_ms > 0) == record.attempted
        if record.loss is not None:
            losses.append(record.loss)

    assert len(predictor.buffer) == cfg.capacity
    assert all(not tensor.requires_grad for pair in predictor.buffer for tensor in pair)
    # Ignore startup samples with missing history.
    assert sum(losses[-6:]) < sum(losses[2:8]) / 4
    weights = [p.clone() for p in predictor.model.parameters()]
    predictor.predict(target, residual)
    frozen = predictor.observe(state(37), train=False)
    assert frozen.loss is None
    for old, new in zip(weights, predictor.model.parameters()):
        torch.testing.assert_close(new, old, rtol=0, atol=0)


def test_changed_inlet_lift_and_history_order():
    grid = make_tube_domain(16, 8)
    predictor = InSituVelocityPressurePredictor(grid)

    def state(speed):
        x, y = grid.zeros(1, dtype=torch.double)
        return (x + speed, y), torch.zeros(1, 16, 8, dtype=torch.double)

    with pytest.raises(RuntimeError, match="predict"):
        predictor.observe(state(1))
    for _ in range(predictor.config.warmup_steps):
        predictor.predict(state(1), lambda u, p: (1, 0))
        predictor.observe(state(1))

    def residual(u, p):
        return (u[0] - 1.5).abs().amax(), grid.divergence(u).abs().amax()

    flux = grid.boundary_flux(torch.tensor([1.5], dtype=torch.double))
    guess, record = predictor.predict(state(1), residual, inflow_delta=0.5, bc_flux=flux)
    assert record.accepted
    torch.testing.assert_close(guess, state(1.5), atol=1e-14, rtol=0)
    with pytest.raises(RuntimeError, match="observe"):
        predictor.predict(state(1.5), residual)
