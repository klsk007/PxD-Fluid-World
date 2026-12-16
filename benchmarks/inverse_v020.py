"""Noisy synthetic twin experiments for sparse-probe assimilation.

Both inversions use the same dynamical equations to generate observations and
fit parameters. No CFDBench labels or full-field samples enter either loss.
"""

from __future__ import annotations

from math import hypot
from time import perf_counter

import torch

from pxd_fluid_world.geometry import condition_vector, mac_to_collocated, make_tube_domain
from pxd_fluid_world.inverse_sensors import (
    SparseSensorSpec,
    invert_hidden_obstacle,
    invert_operating_conditions,
    obstacle_rollout,
)
from pxd_fluid_world.oracle_ns2d import NS2DConfig, NS2DOracle


def _timed(device, fn, *args, **kwargs):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    result = fn(*args, **kwargs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, perf_counter() - start


def _condition(grid, noisy, fast):
    n = grid.nx
    sensors = SparseSensorSpec(
        tuple((int(x * n), y) for x in (0.32, 0.72) for y in (0, 1, n // 2, n - 1))
    )
    # A known uniform state precedes a step change of the inlet velocity.
    # Include wall-adjacent probes to resolve the viscous boundary layers.
    dt, steps = 0.22 / n, 2 if fast else 4
    speed, mu = 1.1, 0.006
    init_speed, init_mu = 0.82, 0.0035
    model = NS2DOracle(NS2DConfig(advection_scheme="legacy"))
    u, v = grid.zeros(dtype=torch.float64)
    u0 = u + 0.7, v
    cond = condition_vector(u.new_tensor(speed), 1.0, u.new_tensor(mu), grid)
    clean = sensors.sample(model.rollout(u0, cond, grid, steps, dt))
    data = noisy(clean)
    fit, seconds = _timed(
        grid.device,
        invert_operating_conditions,
        model,
        u0,
        grid,
        sensors,
        data,
        dt=dt,
        initial_u_bc=init_speed,
        initial_mu=init_mu,
    )
    return {
        "model": "NS2DOracle RK2, initial plug speed 0.7, density 1",
        "steps": steps,
        "dt": dt,
        "sensors": sensors.locations,
        "u_in_true": speed,
        "u_in_initial": init_speed,
        "u_in_estimate": fit.u_bc,
        "u_in_rel_error": abs(fit.u_bc / speed - 1),
        "mu_true": mu,
        "mu_initial": init_mu,
        "mu_estimate": fit.mu,
        "mu_rel_error": abs(fit.mu / mu - 1),
        "loss": fit.loss,
        "evaluations": fit.evaluations,
        "seconds": seconds,
    }


def _tomography(grid, noisy, fast):
    n = grid.nx
    sensors = SparseSensorSpec(
        tuple((int(x * n), int(y * n)) for x in (0.55, 0.68) for y in (0.34, 0.46, 0.58, 0.70))
    )
    true = (0.34, 0.54, 0.115)
    initial = (0.22, 0.44, 0.086)
    steps = 2 if fast else 6
    options = dict(dt=0.21 / n, u_in=1.0, nu=0.002, sharpness=n / 0.65, alpha_min=1e-3)

    def rollout(disk):
        params = torch.tensor(disk, device=grid.device, dtype=torch.float64)
        return obstacle_rollout(grid, params, steps=steps, **options)

    truth = rollout(true)
    data = noisy(sensors.sample(truth))
    results = {}
    for method in ("adjoint", "finite_difference"):
        estimate, seconds = _timed(
            grid.device,
            invert_hidden_obstacle,
            grid,
            sensors,
            data,
            initial=initial,
            gradient=method,
            **options,
        )
        center_error = hypot(estimate.cx - true[0], estimate.cy - true[1])
        results[method] = {
            "estimated": [estimate.cx, estimate.cy, estimate.radius],
            "trajectory": estimate.trajectory,
            "loss": estimate.loss,
            "evaluations": estimate.evaluations,
            "seconds": seconds,
            "center_error_cells": center_error / grid.dx,
            "center_error_pct": 100 * center_error / grid.lx,
            "radius_error_pct": 100 * abs(estimate.radius / true[2] - 1),
        }
        print(f"Tomography {method}: {estimate.evaluations} rollouts, {seconds:.2f} s", flush=True)

    def field(states):
        # Cell-centered u, v, curl in x-major order at the final observation.
        u, v = mac_to_collocated((states[0][-1], states[1][-1]))
        omega = (
            torch.gradient(v, spacing=grid.dx, dim=0)[0]
            - torch.gradient(u, spacing=grid.dy, dim=1)[0]
        )
        return torch.stack((u, v, omega))

    adjoint = results["adjoint"]
    fd = results["finite_difference"]
    fields = {
        "true": field(truth),
        "initial": field(rollout(initial)),
        "estimated": field(rollout(adjoint["estimated"])),
    }
    error = fields["estimated"] - fields["true"]
    return {
        "model": "transient upwind Euler + implicit Brinkman drag and projection",
        "steps": steps,
        **options,
        "sensors": sensors.locations,
        "true": true,
        "initial": initial,
        **adjoint,
        "finite_difference": fd,
        "fd_method": "L-BFGS, batched central differences in 3 logits, epsilon=1e-5",
        "fd_over_adjoint_seconds": fd["seconds"] / adjoint["seconds"],
        "velocity_rmse": error[:2].square().mean().sqrt().item(),
        "vorticity_rmse": error[2].square().mean().sqrt().item(),
        "fields": {k: v.tolist() for k, v in fields.items()},
    }


def run_inverse(device, fast=False):
    """Run both 8-probe fits, preserving measured GPU wall times and final fields."""
    seed, noise_std = 2026, 0.001
    rng = torch.Generator().manual_seed(seed)
    n = 12 if fast else 64
    grid = make_tube_domain(n, n, lx=1.0).to(device)

    def noisy(clean):
        noise = torch.randn(clean.shape, dtype=clean.dtype, generator=rng)
        return clean + noise_std * noise.to(clean.device)

    condition = _condition(grid, noisy, fast)
    print(f"Operating-condition inversion: {condition['seconds']:.2f} s", flush=True)
    return {
        "source": "synthetic twin experiments on a unit square tube, float64",
        "resolution": n,
        "noise_std": noise_std,
        "seed": seed,
        "condition": condition,
        "tomography": _tomography(grid, noisy, fast),
    }
