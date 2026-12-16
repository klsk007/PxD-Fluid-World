"""V5 projected start, differentiable closure, and directional supervision."""

import pytest
import torch

from pxd_fluid_world import (
    MaskedEllipticSCF,
    PxDFluidWorldModelV5,
    UnconstrainedFluidBaselineV5,
    condition_vector,
    jacobian_matching_loss,
    mac_to_collocated,
    make_tube_domain,
)


def test_matched_v5_uses_one_weighted_start_and_one_plan_per_stage_coefficient():
    torch.manual_seed(51)
    grid = make_tube_domain(8, 8, lx=1)
    alpha = torch.ones((8, 8), dtype=torch.float64)
    alpha[2:4, 3:5] = 0.01
    speeds = alpha.new_tensor([1.0, 1.2], requires_grad=True)
    cond = condition_vector(speeds, 1, 0.002, grid)
    solver = MaskedEllipticSCF(grid, preconditioner="multigrid", face_average="harmonic")
    projected = PxDFluidWorldModelV5(channels=4, modes=2)
    unconstrained = UnconstrainedFluidBaselineV5(channels=4, modes=2)
    unconstrained.load_state_dict(projected.state_dict(), strict=True)
    names = [list(m.named_parameters()) for m in [unconstrained, projected]]
    assert [(n, p.shape) for n, p in names[0]] == [(n, p.shape) for n, p in names[1]]
    states, pressure = projected.rollout(
        None, cond, grid, 3, 0.01, alpha=alpha, solver=solver, return_pressure=True
    )
    assert solver.setup_count == 2
    assert torch.isfinite(pressure).all() and pressure.shape == (2, 3, 8, 8)
    assert grid.divergence(states).abs().max() < 1e-11
    initial = projected.prepare(grid, cond, alpha, 0.01).initial_state()
    control = unconstrained.prepare(grid, cond, alpha, 0.01)
    torch.testing.assert_close(control.initial_state(), initial)
    torch.testing.assert_close(
        projected(initial, cond, grid, 0.01, alpha=alpha), tuple(x[:, 0] for x in states)
    )
    assert grid.divergence(control.step(initial)).abs().max() > 1e-3
    with pytest.raises(ValueError, match="pressure"):
        control.step(initial, return_pressure=True)
    mac_to_collocated(states).square().mean().backward()
    assert (speeds.grad.abs() > 0).all()


@pytest.mark.parametrize("engine", [PxDFluidWorldModelV5, UnconstrainedFluidBaselineV5])
def test_log_condition_and_alpha_tangents_and_jm_weight_gradients(engine):
    torch.manual_seed(52)
    model = engine(channels=4, modes=1).double()
    grid = make_tube_domain(8, 8, lx=1)
    params = torch.tensor([1.05, 0.002], dtype=torch.float64).log()
    alpha = 0.4 + 0.55 * torch.rand(8, 8, dtype=torch.float64)
    z = torch.cat((params, alpha.flatten())).requires_grad_()
    directions = torch.zeros(3, len(z), dtype=z.dtype)
    directions[0, 1] = directions[1, 0] = 1
    directions[2, 2:] = torch.randn_like(alpha).flatten() * 0.1

    def predict(x):
        cond = condition_vector(x[..., 0].exp(), 1, x[..., 1].exp(), grid)
        geometry = x[..., 2:].unflatten(-1, (8, 8))
        return mac_to_collocated(model.rollout(None, cond, grid, 2, 0.01, alpha=geometry))

    nominal = predict(z)
    weights = torch.randn_like(nominal)
    (gradient,) = torch.autograd.grad((weights * nominal).sum(), z)
    eps = 1e-5
    increments = eps * torch.stack((directions, -directions), dim=1)
    pairs = predict(z.detach() + increments)
    fd = (pairs[:, 0] - pairs[:, 1]) / (2 * eps)
    expected = (fd * weights).flatten(1).sum(-1)
    torch.testing.assert_close(directions @ gradient, expected, rtol=1e-5, atol=1e-8)
    assert expected.abs().min() > 1e-5

    pairs = pairs.unsqueeze(0)
    reference = 2 * pairs.detach()
    assert jacobian_matching_loss(pairs, pairs, epsilon=eps).item() == 0
    loss = jacobian_matching_loss(pairs, reference, epsilon=eps)
    assert loss.item() == pytest.approx(0.25)
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert model.operator.mix.weights.grad.norm() > 0
    assert (model.operator.head.weight.grad.flatten(1).norm(dim=-1) > 0).all()


def test_matching_loss_weights_each_direction_separately():
    magnitudes = torch.tensor([1e-4, 1e3, 0.0], dtype=torch.float64)
    reference = torch.stack([magnitudes, -magnitudes], 1)[None, :, :, None]
    prediction = reference.clone()
    prediction[:, 0] *= 2
    assert jacobian_matching_loss(prediction, reference).item() == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="epsilon"):
        jacobian_matching_loss(prediction, reference, epsilon=0)
