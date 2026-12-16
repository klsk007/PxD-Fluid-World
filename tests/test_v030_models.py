"""Trace calibration, long skip paths and implicit gradients of the V3 steppers."""

import pytest
import torch

from pxd_fluid_world.geometry import (
    collocated_to_mac,
    condition_vector,
    mac_to_collocated,
    make_cavity_domain,
    make_cylinder_domain,
    make_dam_domain,
    make_tube_domain,
)
from pxd_fluid_world.world_model import (
    FNO2dFluidBaselineV3,
    FluxCalibratedBC,
    PxDFluidWorldModelV3,
    UnconstrainedFluidBaselineV3,
)


def test_flux_calibration_filling_front_and_rescaled_lid():
    torch.manual_seed(30)
    bc = FluxCalibratedBC().double()
    grid = make_tube_domain(16, 12)
    field = torch.zeros(2, 16, 12, dtype=torch.double)
    field[0, 0] = torch.linspace(0.3, 0.7, 12)
    cond = condition_vector(1, 1, 0.01, grid).double()
    x, y = bc(field, cond, grid, dt=0.1)
    # Startup from a short filling front should not instantly set full flow.
    assert field[0].mean() < x[0].mean() < 0.2
    assert x[0, 0] < x[0, -1]
    assert x[1:-1].count_nonzero() == y.count_nonzero() == 0
    torch.testing.assert_close(x[0].sum(), x[-1].sum(), rtol=0, atol=1e-14)
    bc.use_observed_bc_trace = False
    torch.testing.assert_close(bc(field, cond, grid)[0][0], torch.ones_like(x[0]))

    bc.use_observed_bc_trace = True
    cavity = make_cavity_domain(16, 12)
    field[0, :, -1] = 10.0
    normal, lid, _, _ = bc.calibrate(field, cond.expand(2, 6), cavity, 0.1)
    assert normal[0].shape == (2, 17, 12)
    assert all(face.count_nonzero() == 0 for face in normal)
    assert (lid > 9.5).all() and (lid < 10).all()


@pytest.mark.parametrize("builder", [make_cylinder_domain, make_dam_domain])
@pytest.mark.parametrize(
    "model_type", [PxDFluidWorldModelV3, UnconstrainedFluidBaselineV3, FNO2dFluidBaselineV3]
)
def test_obstacle_rollout_gradients_and_mass(model_type, builder):
    torch.manual_seed(301)
    grid = builder(20, 16)
    model = model_type(latent_channels=8, modes=2)
    speed = torch.tensor([0.7, 1.1], dtype=torch.double, requires_grad=True)
    cond = condition_vector(speed, 1, 0.005, grid)
    initial = torch.randn(2, 20, 16, dtype=torch.double, requires_grad=True)
    state = model.rollout(collocated_to_mac(initial * 0.05), cond, grid, 2, 0.02)
    assert state[0].shape == (2, 2, 21, 16)
    for face, mask in zip(state, grid.solid):
        assert face.dtype == torch.double and face[..., mask].count_nonzero() == 0
    # Unprojected baselines conserve total flux but need not be locally solenoidal.
    inflow, outflow = (state[0][..., i, :].sum(-1) for i in (0, -1))
    torch.testing.assert_close(inflow, outflow, rtol=0, atol=1e-11)
    peak = grid.divergence(state).abs().amax()
    if model_type is PxDFluidWorldModelV3:
        assert peak < 1e-10
    else:
        assert peak > 1e-6
    mac_to_collocated(state)[:, -1].square().mean().backward()
    assert speed.grad.isfinite().all() and (speed.grad.abs() > 0).all()
    assert initial.grad.isfinite().all() and initial.grad.abs().sum() > 0
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.boundary.gates[-1].weight.grad.abs().sum() > 0


def test_v3_capacity_and_static_ablation():
    projected = PxDFluidWorldModelV3()
    unprojected = UnconstrainedFluidBaselineV3()
    unprojected.load_state_dict(projected.state_dict(), strict=True)
    n_fno = sum(p.numel() for p in FNO2dFluidBaselineV3().parameters())
    n_unet = sum(p.numel() for p in projected.parameters())
    assert 350_000 <= n_fno <= 500_000
    assert abs(n_fno / n_unet - 1) < 0.01
    grid = make_tube_domain(14, 11)
    cond = condition_vector(1, 1, 0.01, grid).double()
    projected.use_observed_bc_trace = False
    state = projected(grid.zeros(dtype=torch.double), cond, grid, 0.05)
    torch.testing.assert_close(state[0][0], torch.ones_like(state[0][0]))


def test_calibrated_unroll_implicit_derivative():
    torch.manual_seed(302)
    model = PxDFluidWorldModelV3(latent_channels=6, modes=2).double()
    grid = make_cylinder_domain(12, 12)
    seed = torch.randn(2, 12, 12, dtype=torch.double) * 0.05
    speed = torch.tensor(1.1, dtype=torch.double, requires_grad=True)

    def objective(value):
        cond = condition_vector(value, 1, 0.01, grid)
        faces, pressure = model.rollout(
            collocated_to_mac(seed), cond, grid, 2, 0.01, return_pressure=True
        )
        return pressure[-1].square().mean() + faces[0][-1, 8, 6]

    (gradient,) = torch.autograd.grad(objective(speed), speed)
    with torch.no_grad():
        eps = 1e-5
        fd = (objective(speed + eps) - objective(speed - eps)) / (2 * eps)
    torch.testing.assert_close(gradient, fd, rtol=1e-5, atol=1e-8)
