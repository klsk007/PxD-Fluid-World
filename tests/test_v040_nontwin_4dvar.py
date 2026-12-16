"""Non-twin sampling, input Jacobians, segment replay and a small CPU inversion."""

from dataclasses import replace

import pytest
import torch

from pxd_fluid_world import (
    LongHorizon4DVarConfig,
    NS2DConfig,
    NS2DOracle,
    PhysicalProbeSpec,
    PxDFluidWorldModelV4,
    UnconstrainedFluidBaselineV4,
    XLSCFState,
    condition_vector,
    invert_long_horizon_vortex_4dvar,
    mac_to_collocated,
    make_cylinder_domain,
    make_tube_domain,
    obstacle_rollout,
    sample_sharp_nontwin_observations,
)
from pxd_fluid_world.inverse_sensors import _rollout_4dvar


def test_bilinear_physical_probes_are_independent_of_resolution():
    probes = PhysicalProbeSpec(((0.237, 0.314), (0.806, 0.111), (1.375, 0.712)))

    def exact(x, y):
        return 0.3 + 2 * x - y + x * y, x + 0.7 * y - 2 * x * y

    xy = torch.tensor(probes.locations, dtype=torch.double)
    expected = torch.stack(exact(*xy.T), -1)
    for n in (64, 128, 256):
        grid = make_tube_domain(n, n, lx=1.5, ly=0.8)
        faces = torch.arange(n + 1, dtype=torch.double)
        cells = faces[:-1] + 0.5
        u = exact(faces[:, None] * grid.dx, cells * grid.dy)[0]
        v = exact(cells[:, None] * grid.dx, faces * grid.dy)[1]
        batch = tuple(torch.stack([a, 2 * a]).requires_grad_() for a in (u, v))
        data = probes.sample(batch, grid)
        torch.testing.assert_close(data, torch.stack([expected, 2 * expected]), atol=1e-14, rtol=0)
        for g in torch.autograd.grad(data.sum(), batch):
            # Each disjoint site contributes four weights to each component.
            assert g[0].count_nonzero() == 4 * len(probes.locations)
            assert g[0].sum().item() == pytest.approx(len(probes.locations))


def test_sharp_readout_precedes_reference_restriction_and_uses_fine_time():
    fine = make_cylinder_domain(16, 16, lx=1, cx=0.31, cy=0.44, radius=0.13)
    probes = PhysicalProbeSpec(((0.473, 0.38), (0.536, 0.57)))
    cond = condition_vector(
        torch.tensor(1.04, dtype=torch.double, requires_grad=True), 1, 0.002, fine
    )
    dt = 0.006
    actual = sample_sharp_nontwin_observations(fine, cond, 4, dt, 2, probes, 0.003, 7)
    assert not actual.observations.requires_grad
    assert torch.equal(actual.fine_mask, ~fine.fluid_mask)
    assert actual.mask.shape == (8, 8)
    oracle = NS2DOracle(NS2DConfig(dt=dt, preconditioner="multigrid"))
    init = oracle.initial_state(cond.detach(), fine)
    states = oracle.rollout(init, cond.detach(), fine, steps=4)
    clean = probes.sample(states, fine)[1::2]
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(7), dtype=torch.double)
    torch.testing.assert_close(actual.observations, clean + 0.003 * noise)
    coarse = make_tube_domain(8, 8, lx=1)
    assert coarse.divergence(actual.velocity).abs().max() < 1e-10
    assert (probes.sample(actual.velocity, coarse) - clean).abs().max() > 0.001
    with pytest.raises(ValueError, match="fluid"):
        inside = PhysicalProbeSpec(((0.31, 0.44),))
        sample_sharp_nontwin_observations(fine, cond, 4, dt, 2, inside, 0, 1)
    with pytest.raises(ValueError, match="intervals"):
        sample_sharp_nontwin_observations(fine, cond, 3, dt, 2, probes, 0, 1)
    with pytest.raises(ValueError, match="outside"):
        PhysicalProbeSpec(((1.12, 0.54),)).sample(states, fine)


def test_v4_sternheimer_every_pixel_and_condition_vs_central_differences():
    torch.manual_seed(40)
    model = PxDFluidWorldModelV4(channels=6, modes=2).double()
    grid = make_tube_domain(8, 8, lx=1)
    initial = tuple(0.15 * torch.randn_like(x) for x in grid.zeros(dtype=torch.double))
    initial[0].add_(1)
    alpha = 0.1 + 0.8 * torch.rand(64, dtype=torch.double)
    cond = condition_vector(alpha.new_tensor(1.1), 1.05, 0.015, grid)
    z = torch.cat((alpha, cond)).requires_grad_()
    weights = torch.randn(2, 3, 8, 8, dtype=torch.double)

    def objective(params):
        states, pressure = model.rollout(
            initial,
            params[..., -6:],
            grid,
            steps=2,
            dt=0.012,
            alpha=params[..., :-6].unflatten(-1, (8, 8)),
            return_pressure=True,
        )
        assert grid.divergence(states).abs().max() < 1e-10
        fields = torch.cat((mac_to_collocated(states), pressure.unsqueeze(-3) * 0.012), -3)
        return (fields * weights).sum((-4, -3, -2, -1))

    (gradient,) = torch.autograd.grad(objective(z), z)
    with torch.no_grad():
        # Evaluate every two-sided perturbation together using independent batched solves.
        eps = 1e-5 * torch.cat((torch.ones_like(alpha), cond))
        offsets = torch.diag(eps)
        central = (objective(z + offsets) - objective(z - offsets)) / (2 * eps)
    torch.testing.assert_close(gradient, central, rtol=1e-5, atol=0)


@pytest.mark.parametrize("projected", [True, False])
def test_v4_matched_batched_training_and_xl_history(projected):
    torch.manual_seed(41)
    constrained = PxDFluidWorldModelV4(channels=8)
    baseline = UnconstrainedFluidBaselineV4(channels=8)
    baseline.load_state_dict(constrained.state_dict(), strict=True)
    assert sum(p.numel() for p in baseline.parameters()) == sum(
        p.numel() for p in constrained.parameters()
    )
    model = constrained if projected else baseline
    grid = make_tube_domain(16, 12)
    speed = torch.tensor([0.9, 1.1], dtype=torch.double, requires_grad=True)
    cond = condition_vector(speed, 1, 0.004, grid)
    alpha = torch.full((16, 12), 0.95, dtype=torch.double)
    alpha[3:6, 4:7] = 0.05
    alpha.requires_grad_()
    initial = grid.zeros(dtype=torch.double)
    initial[0].fill_(1.0)
    history = XLSCFState()
    states = model.rollout(initial, cond, grid, 2, 0.01, alpha=alpha, xl_state=history)
    assert states[0].shape == (2, 2, 17, 12)
    peak = grid.divergence(states).abs().max()
    if projected:
        assert peak < 1e-10
        assert history.step_predict() is not None and not history.step_predict().requires_grad
    else:
        assert peak > 1e-3
        assert history.step_predict() is None
        with pytest.raises(ValueError, match="pressure"):
            model.step(initial, cond, grid, 0.01, alpha=alpha, return_pressure=True)
    with torch.no_grad():
        first = model(initial, cond, grid, 0.01, alpha=alpha)
        torch.testing.assert_close(first, tuple(x[:, 0] for x in states))
    loss = mac_to_collocated(states).square().mean()
    loss.backward()
    for tensor in (speed, alpha, *model.parameters()):
        assert tensor.grad is not None and tensor.grad.isfinite().all()
    assert model.operator.mix.weights.grad.abs().sum() > 0
    assert alpha.grad.abs().sum() > 0 and (speed.grad.abs() > 0).all()


PROBES = PhysicalProbeSpec(((0.56, 0.32), (0.61, 0.51), (0.82, 0.44)))


@pytest.mark.parametrize("engine", [None, PxDFluidWorldModelV4, UnconstrainedFluidBaselineV4])
def test_checkpoint_replays_last_frame_loss_across_all_segments(engine):
    grid = make_tube_domain(8, 8, lx=1)
    model = None if engine is None else engine(channels=4, modes=1).double()
    cfg = LongHorizon4DVarConfig(horizon_schedule=(1, 3), dt=0.012)
    rng = torch.Generator().manual_seed(40)
    alpha = torch.rand(8, 8, dtype=torch.double, generator=rng).mul(0.4).add(0.55)
    alpha.requires_grad_()
    operating = alpha.new_tensor([1.04, 0.002], requires_grad=True)

    def gradient(segment):
        cond = condition_vector(operating[0], 1, operating[1], grid)
        trial = replace(cfg, checkpoint_steps=segment)
        fields = _rollout_4dvar(grid, alpha, cond, 3, trial, model)
        loss = PROBES.sample(fields, grid)[-1].square().sum()
        return (loss.detach(), *torch.autograd.grad(loss, (alpha, operating)))

    # The final segment has just one step. A detach at its entrance loses
    # the dependence on both earlier steps even when the value is unchanged.
    direct, replayed = gradient(0), gradient(2)
    torch.testing.assert_close(replayed, direct, rtol=1e-10, atol=1e-12)
    assert replayed[1].norm() > 0 and (replayed[2].abs() > 0).all()
    if model is not None:
        assert all(p.grad is None for p in model.parameters())
    else:
        # Independently differentiate the unsegmented public PDE map. This
        # checks the plug initial condition and inflow lift as well as viscosity.
        def evaluate(params):
            fields = obstacle_rollout(
                grid, alpha=alpha.detach(), steps=3, dt=cfg.dt, u_in=params[0], nu=params[1]
            )
            return PROBES.sample(fields, grid)[-1].square().sum()

        h = 1e-6
        op = operating.detach()
        deltas = torch.eye(2, dtype=op.dtype) * h
        fd = torch.stack([(evaluate(op + d) - evaluate(op - d)) / (2 * h) for d in deltas])
        torch.testing.assert_close(replayed[2], fd, rtol=1e-5, atol=1e-9)


def test_progressive_disk_fit_and_fixed_condition_pixel_fit_on_sharp_data():
    grid = make_tube_domain(8, 8, lx=1)
    fine = make_cylinder_domain(16, 16, lx=1, cx=0.31, cy=0.45, radius=0.13)
    cond = condition_vector(1.03, 1, 0.002, fine)
    truth = sample_sharp_nontwin_observations(fine, cond, 4, 0.006, 2, PROBES, 0.002, 7)
    cfg = LongHorizon4DVarConfig(
        dt=0.012,
        horizon_schedule=(1, 2),
        iterations=(1, 2),
        checkpoint_steps=1,
        initial_geometry=(0.25, 0.50, 0.1),
    )
    result = invert_long_horizon_vortex_4dvar(grid, PROBES, truth.observations, config=cfg)
    assert result.geometry != cfg.initial_geometry and result.geometry is not None
    assert result.u_in != pytest.approx(cfg.initial_u_in)
    assert result.mu != pytest.approx(cfg.initial_mu)
    assert result.horizon_history == (1, 2, 2, 2)
    assert result.loss_history[-1] < result.loss_history[0]
    assert result.peak_divergence < 1e-10
    assert result.velocity[0].shape == (2, 9, 8)
    error = PROBES.sample(result.velocity, grid) - truth.observations
    assert result.loss_history[-1] == pytest.approx(error.square().mean().item())

    cfg = replace(
        cfg,
        initial_geometry=None,
        optimize_conditions=False,
        iterations=1,
        upstream_limit=0.5,
        substeps=2,
        pixel_factor=2,
        checkpoint_steps=0,
    )
    result = invert_long_horizon_vortex_4dvar(grid, PROBES, truth.observations, config=cfg)
    assert result.u_in == pytest.approx(cfg.initial_u_in)
    assert result.mu == pytest.approx(cfg.initial_mu)
    assert result.geometry is None
    assert result.velocity[1].shape == (2, 8, 9)
    assert result.alpha.shape == (8, 8)
    assert (result.alpha[4:] == 1).all() and (result.alpha[:4] < 1).all()
    blocks = result.alpha.reshape(4, 2, 4, 2)
    assert torch.equal(blocks.amin((1, 3)), blocks.amax((1, 3)))


def test_continuation_requires_nested_horizons_and_complete_data():
    with pytest.raises(ValueError, match="increasing horizons"):
        LongHorizon4DVarConfig(horizon_schedule=(2, 1))
    with pytest.raises(ValueError, match="increasing horizons"):
        LongHorizon4DVarConfig(horizon_schedule=(1, 2), iterations=(1,))
    with pytest.raises(ValueError, match="observations"):
        invert_long_horizon_vortex_4dvar(make_tube_domain(8, 8), PROBES, torch.zeros(2, 3, 2))
