"""Synthetic sparse-probe twin inversions and synchronized gradient scaling."""

from dataclasses import asdict

import torch

from pxd_fluid_world.geometry import make_tube_domain
from pxd_fluid_world.inverse_sensors import (
    FreeformTomographyConfig,
    SparseSensorSpec,
    benchmark_adjoint_vs_fd_gradient,
    freeform_obstacle_alpha,
    invert_freeform_obstacle_field,
    obstacle_rollout,
    tomography_field,
)


def _obstacles(grid):
    # Define the phantoms in 64-cell coordinates and resample at cell centers.
    x = (torch.arange(grid.nx, device=grid.device)[:, None] + 0.5) * 64 / grid.nx - 0.5
    y = (torch.arange(grid.ny, device=grid.device) + 0.5) * 64 / grid.ny - 0.5
    upright = (x >= 16) & (x < 24) & (y >= 20) & (y < 44)
    foot = (x >= 16) & (x < 40) & (y >= 20) & (y < 28)
    lower = (x - 19.5).square() + (y - 26).square() < 5.3**2
    upper = (x - 36.5).square() + (y - 38).square() < 5.3**2
    return {"L": upright | foot, "twins": lower | upper}


def run_tomography(device, fast=False):
    """Use one common near-body array outside both solids on the 64² grid."""
    seed, noise_std = 2026, 1e-3
    rng = torch.Generator().manual_seed(seed)
    n, steps = (16, 2) if fast else (64, 5)
    grid = make_tube_domain(n, n, lx=1.0).to(device)
    cfg = FreeformTomographyConfig(dt=0.21 / n, max_iter=8 if fast else 180)
    xs = (3, 6, 7, 11) if fast else (14, 25, 31, 42)
    ys = (4, 7, 8, 9, 10, 11) if fast else (17, 28, 31, 35, 41, 46)
    sensors = SparseSensorSpec(tuple((x, y) for x in xs for y in ys), include_pressure=True)
    cases = {}
    for name, obstacle in _obstacles(grid).items():
        if any(obstacle[x, y] for x, y in sensors.locations):
            raise ValueError("a synthetic sensor lies inside a hidden body")
        alpha = 1 - (1 - cfg.alpha_min) * obstacle.double()
        states, p = obstacle_rollout(
            grid,
            alpha=alpha,
            steps=steps,
            dt=cfg.dt,
            nu=cfg.nu,
            u_in=cfg.u_in,
            return_pressure=True,
        )
        clean = sensors.sample(states, p)
        noise = torch.randn(clean.shape, dtype=clean.dtype, generator=rng).to(device)
        truth = tuple(v[-1] for v in states)
        fit = invert_freeform_obstacle_field(
            grid,
            sensors,
            clean + noise_std * noise,
            config=cfg,
            true_alpha=alpha,
            true_velocity=truth,
        )
        initial = freeform_obstacle_alpha(torch.full_like(alpha, cfg.initial_logit), cfg.alpha_min)
        cases[name] = {
            key: getattr(fit, key)
            for key in (
                "iou",
                "dice",
                "velocity_rmse",
                "vorticity_rmse",
                "wake_velocity_rmse",
                "wake_vorticity_rmse",
                "iterations",
                "seconds",
                "forward_rollouts",
                "backward_rollouts",
                "loss_history",
                "objective_history",
                "iou_history",
            )
        }
        cases[name]["fields"] = {
            "true": tomography_field(grid, alpha, truth).tolist(),
            "initial": tomography_field(grid, initial, fit.initial_velocity).tolist(),
            "estimated": tomography_field(grid, fit.alpha, fit.velocity).tolist(),
        }
        print(f"Tomography {name}: IoU={fit.iou:.4f}, {fit.seconds:.2f} s", flush=True)
    return dict(
        resolution=n,
        steps=steps,
        config=asdict(cfg),
        noise_std=noise_std,
        seed=seed,
        sensors=sensors.locations,
        cases=cases,
        num_params=n * n,
        source="Synthetic twin experiments, unit-square plug-flow channel, float64",
        channels=["u", "v", "p"],
        fields=["alpha", "u", "v", "curl"],
        metrics="Last frame, wake x >= 5/8. Loss history is scaled probe MSE.",
    )


def run_scaling(device, fast=False):
    """Report all measured trajectories, including the unperturbed FD baseline."""
    n, steps = (8, 2) if fast else (64, 5)
    sizes = (3, 16, 64) if fast else (3, 16, 64, 256, 1024, 4096)
    grid = make_tube_domain(n, n, lx=1.0).to(device)
    dt, batch_size, seed = 0.21 / n, 64, 2026
    rows = []
    for size in sizes:
        (row,) = benchmark_adjoint_vs_fd_gradient(
            grid, (size,), steps=steps, dt=dt, batch_size=batch_size, seed=seed
        )
        print(
            f"Gradient P={size}: FD / adjoint {row['speedup']:.2f}x, "
            f"relative L2 error {row['relative_error']:.3e}",
            flush=True,
        )
        rows.append(row)
    return dict(
        resolution=n,
        steps=steps,
        dt=dt,
        batch_size=batch_size,
        seed=seed,
        rows=rows,
        objective="24-probe clean velocity MSE in a unit-square channel, float64",
        error="Relative L2 vs all central differences and up to 16 random coordinates",
        memory="Peak additional CUDA tensor allocation during each timed gradient (bytes)",
        timing="Synchronized wall time excluding one adjoint and one FD mini-batch warm-up",
    )
