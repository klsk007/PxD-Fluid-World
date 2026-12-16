"""Free-form identifiability, pixel derivatives and measured FD accounting."""

import pytest
import torch

from pxd_fluid_world.geometry import make_tube_domain
from pxd_fluid_world.inverse_sensors import (
    FreeformTomographyConfig,
    SparseSensorSpec,
    benchmark_adjoint_vs_fd_gradient,
    freeform_obstacle_alpha,
    invert_freeform_obstacle_field,
    obstacle_rollout,
)


def test_all_pixel_gradients_include_pressure_and_time_coupling():
    grid = make_tube_domain(8, 6, lx=1.2)
    sensors = SparseSensorSpec(((2, 4), (4, 3), (6, 1)), include_pressure=True)
    z = torch.randn((8, 6), generator=torch.Generator().manual_seed(29), dtype=torch.float64)
    z.requires_grad_()

    def loss(logits):
        states, pressure = obstacle_rollout(
            grid, alpha=freeform_obstacle_alpha(logits), steps=3, dt=0.02, return_pressure=True
        )
        assert grid.divergence(states).abs().max() < 1e-10
        probes = sensors.sample(states, pressure * 0.02)
        return probes.square().mean((-3, -2, -1))

    grad = torch.autograd.grad(loss(z), z)[0].flatten()
    h = 1e-5
    delta = h * torch.eye(z.numel(), dtype=z.dtype).reshape(-1, *z.shape)
    plus, minus = loss(z.detach() + torch.cat((delta, -delta))).chunk(2)
    fd = (plus - minus) / (2 * h)
    assert (grad - fd).norm() / fd.norm() < 1e-5


def test_noisy_pixel_recovery_preserves_shape_and_accounting():
    grid = make_tube_domain(10, 10, lx=1)
    sensors = SparseSensorSpec(
        tuple((x, y) for x in (2, 5, 6) for y in (2, 4, 5, 7)), include_pressure=True
    )
    config = FreeformTomographyConfig(dt=0.02, max_iter=12, gradient_smoothing=0.65)
    truth = torch.ones(10, 10, dtype=torch.float64)
    truth[3:5, 3:7] = config.alpha_min
    velocity, p = obstacle_rollout(grid, alpha=truth, steps=2, dt=config.dt, return_pressure=True)
    clean = sensors.sample(velocity, p)
    data = clean + 1e-3 * torch.randn(
        clean.shape, dtype=clean.dtype, generator=torch.Generator().manual_seed(4)
    )
    fit = invert_freeform_obstacle_field(grid, sensors, data, config=config, true_alpha=truth)
    assert fit.alpha.shape == truth.shape
    assert (fit.alpha >= config.alpha_min).all() and (fit.alpha <= 1).all()
    assert torch.equal(fit.mask, fit.alpha < 0.5)
    assert fit.forward_rollouts == len(fit.loss_history) == config.max_iter + 1
    assert fit.backward_rollouts == fit.iterations == config.max_iter
    assert fit.loss_history[-1] < 0.35 * fit.loss_history[0]
    assert fit.iou == fit.iou_history[-1] and fit.iou > 0.4
    assert fit.dice == pytest.approx(2 * fit.iou / (1 + fit.iou))
    assert fit.seconds > 0 and fit.velocity_rmse > 0 and fit.vorticity_rmse > 0
    assert fit.wake_velocity_rmse > 0 and fit.wake_vorticity_rmse > 0


def test_fit_without_reference_and_velocity_only():
    grid = make_tube_domain(6, 4)
    sensors = SparseSensorSpec(((3, 1),))
    truth = torch.ones(6, 4, dtype=torch.float64)
    truth[2, 1] = 0.02
    data = sensors.sample(obstacle_rollout(grid, alpha=truth, steps=1, dt=0.01))
    config = FreeformTomographyConfig(dt=0.01, max_iter=2, gradient_smoothing=0)
    fit = invert_freeform_obstacle_field(grid, sensors, data, config=config)
    scored = invert_freeform_obstacle_field(grid, sensors, data, config=config, true_alpha=truth)
    torch.testing.assert_close(fit.alpha, scored.alpha)
    assert fit.iou is None and fit.velocity_rmse is None and not fit.iou_history


def test_batched_fd_counts_and_error_with_partial_last_batch():
    grid = make_tube_domain(8, 8, lx=1)
    rows = benchmark_adjoint_vs_fd_gradient(grid, (3, 16), steps=2, batch_size=11)
    for row in rows:
        assert row["adjoint_forward"] == row["adjoint_backward"] == 1
        assert row["fd_forward"] == 2 * row["num_params"] + 1
        assert row["fd_backward"] == 0
        assert row["relative_error"] < 1e-6
        assert row["subset_relative_error"] < 1e-6
        assert row["fd_ms"] > 0 and row["adjoint_ms"] > 0
        assert row["speedup"] == pytest.approx(row["fd_ms"] / row["adjoint_ms"])
        assert row["adjoint_peak_bytes"] is None and row["fd_peak_bytes"] is None


def test_invalid_field_inputs():
    grid = make_tube_domain(8, 6)
    with pytest.raises(ValueError, match="permeability"):
        obstacle_rollout(grid, alpha=torch.zeros(8, 6), steps=1, dt=0.01)
    with pytest.raises(ValueError, match="either"):
        obstacle_rollout(grid, torch.ones(3), alpha=torch.ones(8, 6), steps=1, dt=0.01)
    with pytest.raises(ValueError, match="configuration"):
        FreeformTomographyConfig(tv_epsilon=0)
    with pytest.raises(ValueError, match="observations"):
        invert_freeform_obstacle_field(grid, SparseSensorSpec(((8, 4),)), torch.zeros(1, 1, 2))
