"""Sparse probes and differentiable operating-condition inversion."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from .geometry import MAC, MaskedMACGrid, condition_vector, mac_to_collocated, make_tube_domain
from .oracle_ns2d import NS2DOracle

if TYPE_CHECKING:
    from .world_model import PxDFluidWorldModel


@dataclass(frozen=True)
class SparseSensorSpec:
    """Cell indices in (x, y) order, with optional co-located pressure measurements."""

    locations: tuple[tuple[int, int], ...]
    include_pressure: bool = False

    def __post_init__(self) -> None:
        if not self.locations or any(x < 0 or y < 0 for x, y in self.locations):
            raise ValueError("expected one or more nonnegative cell index pairs")

    def sample(self, velocity: MAC, pressure: Tensor | None = None) -> Tensor:
        """Gather (..., sensors, channels) in u, v, [p] order from a state or trajectory."""
        x, y = zip(*self.locations)
        velocity_cells = mac_to_collocated(velocity)
        probes = velocity_cells[..., list(x), list(y)].transpose(-2, -1)
        if self.include_pressure:
            if pressure is None:
                raise ValueError("pressure probes require a pressure field")
            p = pressure[..., list(x), list(y)]
            probes = torch.cat((probes, p.unsqueeze(-1)), dim=-1)
        return probes


@dataclass(frozen=True)
class InversionResult:
    u_bc: float
    mu: float
    loss: float
    evaluations: int


def invert_operating_conditions(
    model: NS2DOracle | PxDFluidWorldModel,
    u0_mac: MAC,
    grid: MaskedMACGrid,
    sensors: SparseSensorSpec,
    observations: Tensor,
    *,
    dt: float,
    initial_u_bc: float,
    initial_mu: float,
    rho: float = 1.0,
    max_iter: int = 15,
) -> InversionResult:
    """Fit positive speed and viscosity to a single (time, sensors, channels) series.

    The initial velocity and model weights are held fixed. L-BFGS operates in
    log coordinates and differentiates each trial rollout.
    The objective is the unweighted mean squared residual over all probes.
    """
    if not all(isfinite(x) and x > 0 for x in (initial_u_bc, initial_mu, rho, dt)):
        raise ValueError("initial speed, viscosity, density and dt must be finite and positive")
    if max_iter < 1 or any(component.ndim != 2 for component in u0_mac):
        raise ValueError("expected max_iter >= 1 and a single unbatched initial state")
    channels = 3 if sensors.include_pressure else 2
    if (
        observations.ndim != 3
        or observations.shape[0] < 1
        or observations.shape[1:] != (len(sensors.locations), channels)
        or not observations.isfinite().all()
    ):
        raise ValueError("expected finite observations of shape (time, sensors, channels)")
    for x, y in sensors.locations:
        if x >= grid.nx or y >= grid.ny or not grid.fluid_mask[x, y]:
            raise ValueError("sensors must lie in fluid cells")

    u0 = u0_mac[0].detach(), u0_mac[1].detach()
    grid = grid.to(u0[0].device)
    data = observations.detach().to(u0[0])
    log_params = data.new_tensor([initial_u_bc, initial_mu]).log().requires_grad_()
    optimizer = torch.optim.LBFGS(
        [log_params],
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
    )
    evaluations = 0

    def objective() -> Tensor:
        nonlocal evaluations
        evaluations += 1
        speed, mu = log_params.exp().unbind()
        cond = condition_vector(speed, data.new_tensor(rho), mu, grid)
        if sensors.include_pressure:
            states, p = model.rollout(u0, cond, grid, len(data), dt, return_pressure=True)
            prediction = sensors.sample(states, p)
        else:
            prediction = sensors.sample(model.rollout(u0, cond, grid, len(data), dt))
        return (prediction - data).square().mean()

    def closure() -> Tensor:
        loss = objective()
        # Request only parameter gradients so inversion leaves model .grad fields alone.
        (log_params.grad,) = torch.autograd.grad(loss, log_params)
        return loss.detach()

    optimizer.step(closure)
    with torch.no_grad():
        speed, mu = log_params.exp().tolist()
        loss = objective().item()
        return InversionResult(speed, mu, loss, evaluations)


def run_inversion_demo(seed: int = 0) -> dict[str, float | int]:
    """Recover two conditions after a change of inlet speed in a short tube rollout."""
    grid = make_tube_domain(8, 6)
    oracle = NS2DOracle()
    sensors = SparseSensorSpec(((2, 0), (3, 2), (5, 4), (6, 5)))
    speed, mu, dt, steps, noise = 1.1, 0.06, 0.04, 2, 0.001
    true_cond = condition_vector(*torch.tensor((speed, 1.0, mu), dtype=torch.float64), grid)
    # The known initial plug flow is independent of both unknowns.
    initial_cond = condition_vector(*torch.tensor((0.7, 1.0, 0.03), dtype=torch.float64), grid)
    u0 = oracle.initial_state(initial_cond, grid)
    clean = sensors.sample(oracle.rollout(u0, true_cond, grid, steps, dt))
    rng = torch.Generator().manual_seed(seed)
    data = clean + noise * torch.randn(clean.shape, dtype=clean.dtype, generator=rng)
    estimate = invert_operating_conditions(
        oracle, u0, grid, sensors, data, dt=dt, initial_u_bc=0.8, initial_mu=0.035
    )
    return {
        "u_bc_true": speed,
        "u_bc_estimate": estimate.u_bc,
        "u_bc_rel_error": abs(estimate.u_bc / speed - 1),
        "mu_true": mu,
        "mu_estimate": estimate.mu,
        "mu_rel_error": abs(estimate.mu / mu - 1),
        "evaluations": estimate.evaluations,
        "loss": estimate.loss,
        "noise_std": noise,
        "sensors": len(sensors.locations),
        "steps": steps,
    }
