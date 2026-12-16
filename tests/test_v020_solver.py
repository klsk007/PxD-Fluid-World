"""Convergence, symmetry and fixed-point derivatives of XL-PxD-SCF."""

import pytest
import torch

from pxd_fluid_world.elliptic_scf import (
    MaskedEllipticSCF,
    XLSCFState,
    _face_weights,
    _Level,
)
from pxd_fluid_world.geometry import (
    MaskedMACGrid,
    make_cavity_domain,
    make_cylinder_domain,
    make_tube_domain,
)


def test_auxiliary_recurrence_and_restart():
    history = XLSCFState(omega_sq=1.6)
    assert history.step_predict() is None
    p0, p1, p2 = torch.randn(3, 4, 4, requires_grad=True).unbind()
    history.update(p0)
    torch.testing.assert_close(history.step_predict(), p0)
    history.update(p1)
    a2 = p0 + 1.6 * (p1 - p0)
    torch.testing.assert_close(history.step_predict(), a2)
    history.update(p2)
    prediction = history.step_predict()
    assert not prediction.requires_grad
    # Recover the previous level by reversing the recurrence.
    torch.testing.assert_close(2 * a2 - prediction + 1.6 * (p2 - a2), p0)
    history.reset()
    assert history.step_predict() is None


def test_masked_v_cycle_is_symmetric_positive_definite():
    torch.manual_seed(211)
    grid = make_cylinder_domain(24, 16)
    a = torch.rand(2, 24, 16, dtype=torch.float64) + 0.01
    kx, ky = _face_weights(a, grid)
    level = _Level(kx / grid.dx**2, ky / grid.dy**2, grid.fluid_mask)
    level.build(grid.dx, grid.dy)
    x, y = (torch.randn_like(a) * grid.fluid_mask for _ in range(2))
    bx, by = level.cycle(x), level.cycle(y)
    assert ((x * bx).sum((-1, -2)) > 0).all()
    assert bx[..., ~grid.fluid_mask].count_nonzero() == 0
    torch.testing.assert_close(
        (x * by).sum((-1, -2)), (y * bx).sum((-1, -2)), rtol=1e-11, atol=1e-12
    )


@pytest.mark.parametrize("builder", [make_cylinder_domain, make_cavity_domain])
def test_multigrid_warm_start_matches_cold_jacobi(builder):
    torch.manual_seed(71)
    grid = builder(32, 32)
    velocity = tuple(t.normal_() for t in grid.zeros(2, dtype=torch.float64))
    alpha = torch.tensor([0.2, 1.1], dtype=torch.float64)[:, None, None]
    cold = MaskedEllipticSCF(grid, preconditioner="jacobi")
    accelerated = MaskedEllipticSCF(grid, preconditioner="multigrid")
    reference = cold(velocity, alpha=alpha)
    result = accelerated(velocity, alpha=alpha)
    iters = accelerated.last_iters
    assert 0 < iters < cold.last_iters
    torch.testing.assert_close(result, reference, rtol=0, atol=1e-11)
    history = XLSCFState()
    history.update(result[1])
    warm = accelerated(velocity, alpha=alpha, p_init=history.step_predict())
    assert accelerated.last_iters < iters
    assert grid.divergence(warm[0]).abs().amax() < 1e-11
    torch.testing.assert_close(warm, reference, rtol=0, atol=1e-11)


def test_disconnected_neumann_pockets_and_slender_grid():
    torch.manual_seed(5)
    mask = torch.ones(16, 12, dtype=torch.bool)
    mask[3] = mask[10] = False
    pockets = MaskedMACGrid(16, 12, fluid_mask=mask, name="tube", u_bc=0)
    # All fluid faces of this pocket disappear at the coarsest level.
    tiny = torch.zeros(8, 8, dtype=torch.bool)
    tiny[1:3, 1] = True
    isolated = MaskedMACGrid(8, 8, fluid_mask=tiny)
    for grid in (pockets, make_tube_domain(32, 32, lx=3, ly=0.1), isolated):
        solver = MaskedEllipticSCF(grid, preconditioner="multigrid")
        v = tuple(t.normal_() for t in grid.zeros(dtype=torch.float64))
        p0 = torch.randn(grid.nx, grid.ny, dtype=torch.float64)
        out, p = solver(v, p_init=p0)
        assert grid.divergence(out).abs().amax() < 1e-11
        assert p[~grid.fluid_mask].count_nonzero() == 0
        for region in grid.closed_regions:
            assert p[region].mean().abs() < 1e-13


def test_fast_diagonalization_for_large_semicoarsened_tube():
    torch.manual_seed(40)
    grid = make_tube_domain(128, 128, lx=1, ly=0.1)
    velocity = tuple(t.normal_() for t in grid.zeros(dtype=torch.float64))
    solver = MaskedEllipticSCF(grid, preconditioner="multigrid")
    projected, _ = solver(velocity)
    assert solver.last_iters < 50
    assert grid.divergence(projected).abs().amax() < 1e-11


def test_warm_variable_coefficient_adjoint():
    torch.manual_seed(82)
    grid = make_cylinder_domain(16, 12)
    solver = MaskedEllipticSCF(grid, preconditioner="multigrid")
    velocity = tuple(t.normal_() for t in grid.zeros(dtype=torch.float64))
    guess = torch.randn(16, 12, dtype=torch.float64, requires_grad=True)
    alpha = (torch.rand_like(guess) + 0.1).requires_grad_()
    direction = torch.randn_like(alpha)

    def objective(a):
        (u, v), p = solver(velocity, alpha=a, p_init=guess)
        return u.sin().sum() + v.tanh().sum() + p.square().sum()

    loss = objective(alpha)
    forward_iterations = solver.last_iters
    loss.backward()
    assert solver.last_iters == forward_iterations
    assert guess.grad is None
    assert alpha.grad[~grid.fluid_mask].count_nonzero() == 0
    with torch.no_grad():
        eps = 2e-6
        fd = (objective(alpha + eps * direction) - objective(alpha - eps * direction)) / (2 * eps)
    assert fd.abs() > 1e-4
    torch.testing.assert_close((alpha.grad * direction).sum(), fd, rtol=1e-6, atol=1e-7)
