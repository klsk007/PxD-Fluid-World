"""End-to-end checks on the implicit geometry derivative and sparse recovery."""

import pytest
import torch

from pxd_fluid_world.geometry import make_tube_domain
from pxd_fluid_world.inverse_sensors import (
    SparseSensorSpec,
    differentiable_obstacle_alpha,
    invert_hidden_obstacle,
    obstacle_rollout,
)


def test_brinkman_permeability_at_cell_centers():
    grid = make_tube_domain(10, 6)
    # Put the center exactly on a cell and an adjacent center on the interface.
    disk = torch.tensor(
        [2.5 * grid.dx, 2.5 * grid.dy, grid.dx], dtype=torch.float64, requires_grad=True
    )
    alpha = differentiable_obstacle_alpha(grid, *disk, sharpness=40, alpha_min=0.01)
    assert alpha.shape == (10, 6)
    assert 0.01 <= alpha.min() < 0.02 and alpha.max() <= 1
    assert alpha[3, 2].item() == pytest.approx(0.505)
    assert torch.isfinite(torch.autograd.grad(alpha.sum(), disk)[0]).all()
    with pytest.raises(ValueError):
        differentiable_obstacle_alpha(grid, *disk, alpha_min=0.0)


def test_tomography_gradient_matches_all_three_central_differences():
    grid = make_tube_domain(10, 8, lx=1)
    sensors = SparseSensorSpec(((6, 2), (7, 4), (8, 3)))
    disk = torch.tensor([0.33, 0.54, 0.12], dtype=torch.float64, requires_grad=True)

    def cost(geometry):
        states = obstacle_rollout(grid, geometry, steps=3, dt=0.018)
        assert grid.divergence(states).abs().max() < 1e-11
        return sensors.sample(states).square().mean((-3, -2, -1))

    analytic = torch.autograd.grad(cost(disk), disk)[0]
    eps = 1e-6
    delta = eps * torch.eye(3, dtype=disk.dtype)
    values = cost(disk.detach() + torch.cat((delta, -delta)))
    numerical = (values[:3] - values[3:]) / (2 * eps)
    torch.testing.assert_close(analytic, numerical, rtol=2e-6, atol=1e-8)


def test_hidden_disk_recovery_from_only_downstream_velocities():
    grid = make_tube_domain(10, 10, lx=1)
    sensors = SparseSensorSpec(tuple((x, y) for x in (5, 7) for y in (2, 4, 5, 7)))
    truth = torch.tensor([0.32, 0.53, 0.11], dtype=torch.float64)
    clean = sensors.sample(obstacle_rollout(grid, truth, steps=2, dt=0.02))
    noise = torch.randn(clean.shape, dtype=clean.dtype, generator=torch.Generator().manual_seed(8))
    observed = clean + 0.001 * noise
    fit = invert_hidden_obstacle(grid, sensors, observed, initial=(0.24, 0.45, 0.09), dt=0.02)
    assert fit.loss < 0.001 * fit.trajectory[0][-1]
    assert (fit.cx, fit.cy, fit.radius) == pytest.approx(truth.tolist(), abs=0.004)
