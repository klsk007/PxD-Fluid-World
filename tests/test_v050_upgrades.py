"""Numerical order, conservation and trial consistency of the V5 dynamics."""

import math

import pytest
import torch

from pxd_fluid_world.geometry import (
    collocated_to_mac,
    condition_vector,
    make_cavity_domain,
    make_tube_domain,
)
from pxd_fluid_world.oracle_ns2d import (
    BrinkmanIMEXRK2,
    NS2DConfig,
    NS2DOracle,
    brinkman_drag,
    occupancy,
    solid_mask,
)


def test_muscl_default_and_legacy_fraction():
    assert NS2DOracle().config.advection_scheme == "muscl"
    cfg = NS2DConfig(upwind_fraction=0.15)
    assert cfg.advection_scheme == "legacy" and cfg.upwind_fraction == 0.15


def _vortex_error(n, scheme):
    """Taylor–Green vortex, retaining only stencils independent of ghost cells."""
    grid = make_cavity_domain(n, n)
    f = torch.arange(n + 1, dtype=torch.float64) * (2 * torch.pi / n)
    c = f[:-1] + torch.pi / n
    u, v = f.sin()[:, None] * c.cos(), -c.cos()[:, None] * f.sin()
    exact = -torch.pi * (2 * f).sin()
    solver = NS2DOracle(NS2DConfig(advection_scheme=scheme))
    du, dv = solver._rhs((u, v), grid, f[0], f[0])
    errors = (du - exact[:, None], dv - exact)
    return torch.stack([e[2:-2, 2:-2].square().mean() for e in errors]).mean().sqrt()


@pytest.mark.parametrize("scheme, lower, upper", [("muscl", 1.8, 2.1), ("upwind", 0.9, 1.1)])
def test_manufactured_spatial_order(scheme, lower, upper):
    order = math.log2(_vortex_error(64, scheme) / _vortex_error(128, scheme))
    assert lower < order < upper


def test_conservative_fluxes_cancel_in_closed_box():
    grid = make_cavity_domain(16, 12)
    solver = NS2DOracle(NS2DConfig(advection_scheme="muscl"))
    generator = torch.Generator().manual_seed(549)
    state = tuple(x.normal_(generator=generator) for x in grid.zeros(dtype=torch.float64))
    for rate in solver._rhs(grid.enforce_bc(state), grid, torch.tensor(0.0), torch.tensor(0.0)):
        assert rate.sum().abs() < 1e-11


def test_temporal_order_with_variable_but_time_independent_drag():
    """Compare h, h/2, h/4 solutions at t=0.1 with the same spatial operator."""
    grid = make_tube_domain(8, 8, lx=1)
    cond = condition_vector(torch.tensor(0.5, dtype=torch.float64), 1.0, 0.02, grid)
    x = (torch.arange(8, dtype=torch.float64) + 0.5) / 8
    radius = ((x[:, None] - 0.32).square() + (x - 0.46).square()).sqrt()
    alpha = 0.1 + 0.9 * ((radius - 0.22) * 20).sigmoid()
    states = []
    for steps in (4, 8, 16):
        trial = BrinkmanIMEXRK2(grid, cond, alpha, 0.1 / steps, kappa_max=10)
        state = trial.initial_state()
        for _ in range(steps):
            state = trial.step(state)
        states.append(torch.cat([q.flatten() for q in state]))
        assert grid.divergence(state).abs().amax() < 1e-11
    order = math.log2((states[0] - states[1]).norm() / (states[1] - states[2]).norm())
    assert 1.8 < order < 2.2


def test_stiff_limit_damps_solenoidal_flow():
    grid = make_cavity_domain(8, 8)
    cond = condition_vector(0.0, 1.0, 0.01, grid).double()
    alpha = torch.full((8, 8), 0.01, dtype=torch.float64)
    f = torch.linspace(0, torch.pi, 9, dtype=torch.float64)
    psi = f.sin()[:, None] * f.sin()
    state = psi.diff(dim=1) / grid.dy, -psi.diff(dim=0) / grid.dx
    trial = BrinkmanIMEXRK2(grid, cond, alpha, 0.01, kappa_max=1e9)
    for before, after in zip(state, trial.step(state)):
        assert after.norm() < 1e-5 * before.norm()


def test_drag_is_independent_of_substeps_on_cells_and_faces():
    grid = make_tube_domain(10, 8, lx=1)
    cond = condition_vector(1.0, 1.0, 0.001, grid).double()
    theta = torch.linspace(-3, 3, 80, dtype=torch.float64).reshape(10, 8)
    alpha = 0.01 + 0.99 * theta.sigmoid()
    chi = (-theta).sigmoid()
    torch.testing.assert_close(occupancy(alpha), chi)
    assert solid_mask(torch.tensor([0.01, 0.505, 1.0])).tolist() == [True, True, False]
    drag = 1e5 * chi**3
    torch.testing.assert_close(brinkman_drag(alpha), drag)
    face_drag = collocated_to_mac(torch.stack((drag, drag)))
    for dt in (0.003, 0.0015):
        trial = BrinkmanIMEXRK2(grid, cond, alpha, dt)
        scale = dt * trial.gamma
        torch.testing.assert_close((trial.alpha_sub.reciprocal() - 1) / scale, drag)
        for a, k, w, mask in zip(
            trial.face_alpha, face_drag, trial.plan.face_weights(), grid.interior
        ):
            torch.testing.assert_close((a.reciprocal() - 1) / scale, k)
            torch.testing.assert_close(a[mask], w[mask])


def test_weighted_initialization_broadcasts_and_preserves_gradients():
    grid = make_tube_domain(10, 8, lx=1)
    speed = torch.tensor([[0.95], [1.1]], dtype=torch.float64, requires_grad=True)
    cond = condition_vector(speed, 1.0, torch.tensor([0.001, 0.002]), grid)
    alpha = torch.linspace(0.3, 1, 80, dtype=torch.float64).view(10, 8).requires_grad_()
    trial = BrinkmanIMEXRK2(grid, cond, alpha, 0.003)
    state = trial.initial_state()
    assert state[0].shape == (2, 2, 11, 8)
    assert grid.divergence(state).abs().amax() < 1e-11
    assert state[1].abs().amax() > 0.01
    baseline = BrinkmanIMEXRK2(grid, cond, alpha, 0.0015, project=False)
    for a, b in zip(state, baseline.initial_state()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    grads = torch.autograd.grad(state[1].square().sum(), (speed, alpha))
    for grad in grads:
        assert grad.isfinite().all() and grad.norm() > 0
