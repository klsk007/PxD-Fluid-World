"""Adaptive pressure hierarchy, device-block checks and coefficient replay."""

from copy import deepcopy
from dataclasses import FrozenInstanceError

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from pxd_fluid_world.elliptic_scf import MaskedEllipticSCF
from pxd_fluid_world.geometry import MaskedMACGrid, make_cylinder_domain


@pytest.mark.parametrize("average", ["arithmetic", "harmonic"])
def test_plan_replay_and_implicit_gradient(average):
    torch.manual_seed(534)
    grid = make_cylinder_domain(24, 24, lx=1)
    solver = MaskedEllipticSCF(grid, preconditioner="multigrid", face_average=average, profile=True)
    alpha = (0.22 + torch.rand(24, 24, dtype=torch.double)).requires_grad_()
    speed = torch.tensor([0.61, 1.1], dtype=torch.double, requires_grad=True)
    perturb = tuple(x.normal_() * 0.1 for x in grid.zeros(2, dtype=torch.double))

    def rollout(a, u, cache):
        plan = solver.prepare(a) if cache else None
        flux = grid.boundary_flux(u)
        v, _ = solver(grid.zeros(dtype=torch.double), flux, a, plan=plan)

        def step(x, y):
            velocity = x + perturb[0], y + perturb[1]
            return solver(velocity, flux, a, plan=plan)

        return checkpoint(step, *v, use_reentrant=False) if cache else step(*v)

    def loss(result):
        (x, y), p = result
        return x.sin().sum() + y.square().sum() + p.tanh().sum()

    cached = rollout(alpha, speed, True)
    grad = torch.autograd.grad(loss(cached), (alpha, speed))
    assert solver.setup_count == solver.mg_setup_count == 1
    assert solver.last_adjoint_iters > 0 and min(solver.timings.values()) > 0
    direct = rollout(alpha, speed, False)
    torch.testing.assert_close(cached, direct, rtol=0, atol=0)
    reference = torch.autograd.grad(loss(direct), (alpha, speed))
    torch.testing.assert_close(grad, reference, rtol=1e-12, atol=1e-12)
    assert grad[0][~grid.fluid_mask].count_nonzero() == 0
    with torch.no_grad():
        for i, var in enumerate((alpha, speed)):
            direction = torch.randn_like(var)
            h = 2e-6
            plus, minus = [alpha, speed], [alpha, speed]
            plus[i], minus[i] = var + h * direction, var - h * direction
            fd = (loss(rollout(*plus, True)) - loss(rollout(*minus, True))) / (2 * h)
            assert fd.abs() > 1e-6
            assert ((fd - (grad[i] * direction).sum()) / fd).abs() < 1e-5


def test_immutable_trial_plan_rejects_optimizer_changes():
    grid = make_cylinder_domain(16, 16)
    solver = MaskedEllipticSCF(grid)
    alpha = torch.ones(16, 16, dtype=torch.double)
    plan = solver.prepare(alpha)
    with pytest.raises(FrozenInstanceError):
        plan._source = alpha.clone()
    with pytest.raises(ValueError, match="another solver"):
        MaskedEllipticSCF(grid)(grid.zeros(), plan=plan)
    with pytest.raises(ValueError, match="different alpha"):
        solver(grid.zeros(), alpha=alpha.clone(), plan=plan)
    alpha.mul_(0.98)
    with pytest.raises(ValueError, match="changed in place"):
        solver(grid.zeros(), plan=plan)


@pytest.mark.parametrize("preconditioner", ["jacobi", "multigrid"])
def test_block_checks_match_unpadded_pcg(preconditioner):
    torch.manual_seed(586)
    grid = make_cylinder_domain(24, 24, lx=1)
    velocity = tuple(x.normal_() for x in grid.zeros(3, dtype=torch.double))
    flux = grid.boundary_flux(torch.tensor([0, 1e-6, 1.1], dtype=torch.double))
    for component in velocity:
        component[0].zero_()
        component[1].mul_(1e-6)
    alpha = torch.rand(3, 24, 24, dtype=torch.double) + 0.1
    serial = MaskedEllipticSCF(grid, preconditioner=preconditioner, check_interval=1)
    blocked = MaskedEllipticSCF(grid, preconditioner=preconditioner)
    result = blocked(velocity, flux, alpha)
    torch.testing.assert_close(result, serial(velocity, flux, alpha), rtol=0, atol=0)
    assert blocked.last_iters == serial.last_iters
    assert blocked.last_refinement_iters == serial.last_refinement_iters
    assert result[1][0].count_nonzero() == 0
    assert grid.divergence(result[0]).abs().max() < 1e-11


def test_adaptive_multigrid_removes_depth_two_cliff():
    torch.manual_seed(520)
    n = 256
    x = (torch.arange(n, dtype=torch.double)[:, None] + 0.5) / n
    y = x.T
    body = ((x > 0.34) & (x < 0.42) & (y > 0.33) & (y < 0.67)) | (
        (x > 0.34) & (x < 0.59) & (y > 0.3) & (y < 0.4)
    )
    grid = MaskedMACGrid(n, n, name="tube", fluid_mask=~body)
    solver = MaskedEllipticSCF(grid, preconditioner="multigrid", nu=2)
    plan = solver.prepare()
    assert plan.level_shapes == tuple((i, i) for i in (256, 128, 64, 32, 16))
    trial = tuple(x.normal_() for x in grid.zeros(dtype=torch.double))
    velocity, pressure = solver(trial, plan=plan)
    assert solver.last_iters < 45
    assert grid.divergence(velocity).abs().max() < 1e-11
    # v0.4's depth-2 bottom used diagonal scaling above 1,024 cells.
    clipped = deepcopy(plan._precond)
    clipped.coarse.coarse.coarse = None
    rhs = -grid.divergence(grid.enforce_bc(trial))
    baseline, iters = solver._pcg(rhs, plan._level, clipped)
    assert iters > 4 * solver.last_iters
    torch.testing.assert_close(pressure, baseline, rtol=0, atol=1e-11)


def test_large_grid_uses_small_dense_bottom():
    grid = make_cylinder_domain(512, 512, lx=1)
    solver = MaskedEllipticSCF(grid, preconditioner="multigrid")
    plan = solver.prepare()
    assert plan.level_shapes == tuple((i, i) for i in (512, 256, 128, 64, 32, 16))
