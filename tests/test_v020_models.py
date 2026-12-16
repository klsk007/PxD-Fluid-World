"""Energy identities, shape conventions and implicit gradients of V2 steppers."""

import pytest
import torch

from pxd_fluid_world.geometry import (
    MaskedMACGrid,
    condition_vector,
    mac_to_collocated,
    make_cavity_domain,
    make_cylinder_domain,
)
from pxd_fluid_world.world_model import (
    FNO2dFluidBaseline,
    PxDFluidWorldModelV2,
    UnconstrainedFluidBaselineV2,
    _transport_rate,
)


@pytest.mark.parametrize("n,builder", [(32, make_cylinder_domain), (64, make_cavity_domain)])
@pytest.mark.parametrize(
    "model_type", [PxDFluidWorldModelV2, UnconstrainedFluidBaselineV2, FNO2dFluidBaseline]
)
def test_v2_mac_forward_backward(model_type, n, builder):
    torch.manual_seed(12)
    grid = builder(n, n)
    model = model_type(channels=8)
    # Exercise the same mixed precision contract as the GPU benchmark.
    speed = torch.tensor([0.6, 1.1], dtype=torch.double, requires_grad=True)
    cond = condition_vector(speed, 1.0, 0.005, grid)
    state = model(grid.zeros(dtype=torch.double), cond, grid, dt=0.01)
    assert state[0].shape == (2, n + 1, n)
    assert state[1].shape == (2, n, n + 1)
    for face, blocked in zip(state, grid.solid):
        assert face.dtype == torch.double
        assert face[..., blocked].count_nonzero() == 0
    peak = grid.divergence(state).abs().amax((-2, -1))
    if model_type is PxDFluidWorldModelV2:
        assert (peak < 1e-11).all()
    else:
        assert (peak > 1e-6).all()
    mac_to_collocated(state).square().mean().backward()
    assert speed.grad.isfinite().all() and (speed.grad.abs() > 0).all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    for key, p in model.named_parameters():
        if key.endswith("weights"):
            assert p.grad.abs().sum() > 0


def test_v2_rollout_and_parameter_matching():
    torch.manual_seed(27)
    projected = PxDFluidWorldModelV2().double()
    unprojected = UnconstrainedFluidBaselineV2().double()
    unprojected.load_state_dict(projected.state_dict(), strict=True)
    n_fno = sum(p.numel() for p in FNO2dFluidBaseline().parameters())
    n_unet = sum(p.numel() for p in projected.parameters())
    assert abs(n_fno / n_unet - 1) < 0.01

    grid = make_cavity_domain(13, 11)
    profile = torch.linspace(0.5, 1, grid.nx, dtype=torch.double, requires_grad=True)
    grid = grid.with_profile(profile)
    mu = torch.tensor(0.01, dtype=torch.double, requires_grad=True)

    def objective(viscosity):
        cond = condition_vector(0.7, 1.0, viscosity, grid)
        faces, pressure = projected.rollout(
            grid.zeros(dtype=torch.double), cond, grid, steps=3, dt=0.01, return_pressure=True
        )
        assert pressure.shape == (3, 13, 11)
        assert grid.divergence(faces).abs().max() < 1e-11
        return pressure[-1].square().sum() + faces[0][-1, 5, 9]

    dmu, dprofile = torch.autograd.grad(objective(mu), (mu, profile))
    assert dprofile.isfinite().all() and dprofile.abs().sum() > 0
    with torch.no_grad():
        eps = 1e-6
        difference = (objective(mu + eps) - objective(mu - eps)) / (2 * eps)
    torch.testing.assert_close(dmu, difference, atol=1e-9, rtol=1e-5)


def test_transport_skew_and_sgs_dissipation():
    torch.manual_seed(75)
    mask = make_cylinder_domain(16, 12).fluid_mask
    grid = MaskedMACGrid(16, 12, fluid_mask=mask, name="closed")
    faces = grid.enforce_bc(tuple(torch.randn_like(x) for x in grid.zeros(dtype=torch.double)))
    cells = mac_to_collocated(faces) * mask
    speed = cells.new_tensor(0.0)
    nu = PxDFluidWorldModelV2.sgs_viscosity(torch.randn_like(cells[0]), cells.new_tensor(1.0), grid)
    assert (nu >= 0).all()
    advection = _transport_rate(faces, cells, 0 * nu, speed, grid)
    damped = _transport_rate(faces, cells, nu * mask, speed, grid)
    assert (advection * cells).sum().abs() < 1e-11
    assert (damped * cells).sum() < 0
