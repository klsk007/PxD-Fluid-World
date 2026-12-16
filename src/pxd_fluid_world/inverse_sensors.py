"""Sparse-probe assimilation of operating conditions and smooth obstacle geometry."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor

from .elliptic_scf import MaskedEllipticSCF
from .geometry import (
    MAC,
    MaskedMACGrid,
    collocated_to_mac,
    condition_vector,
    mac_to_collocated,
    make_tube_domain,
)
from .oracle_ns2d import NS2DOracle

if TYPE_CHECKING:
    from .world_model import PxDFluidWorldModel


def differentiable_obstacle_alpha(
    grid: MaskedMACGrid,
    cx: Tensor | float,
    cy: Tensor | float,
    radius: Tensor | float,
    sharpness: float | None = None,
    alpha_min: float = 1e-3,
) -> Tensor:
    """Smooth circular Brinkman permeability at cell centers, shape (..., nx, ny).

    Geometry and lengths use physical grid coordinates. Sharpness is the inverse
    interface width, defaulting to a transition scale of 0.65 grid cells.
    """
    if sharpness is None:
        sharpness = 1.0 / (0.65 * min(grid.dx, grid.dy))
    if not isfinite(sharpness) or sharpness <= 0 or not 0 < alpha_min < 1:
        raise ValueError("expected positive sharpness and 0 < alpha_min < 1")
    params = torch.broadcast_tensors(
        *(torch.as_tensor(v, device=grid.device) for v in (cx, cy, radius))
    )
    xyz = torch.stack(params, -1)
    if not xyz.is_floating_point():
        xyz = xyz.float()
    if not xyz.isfinite().all() or (xyz[..., 2] <= 0).any():
        raise ValueError("expected finite center and positive radius")
    x = (torch.arange(grid.nx, device=grid.device, dtype=xyz.dtype) + 0.5) * grid.dx
    y = (torch.arange(grid.ny, device=grid.device, dtype=xyz.dtype) + 0.5) * grid.dy
    xy = torch.stack(torch.meshgrid(x, y, indexing="ij"), -1)
    # vector_norm gives a finite subgradient even at a cell-centered obstacle.
    dist = torch.linalg.vector_norm(xy - xyz[..., None, None, :2], dim=-1)
    return alpha_min + (1 - alpha_min) * torch.sigmoid((dist - xyz[..., 2, None, None]) * sharpness)


def obstacle_rollout(
    grid: MaskedMACGrid,
    geometry: Tensor,
    *,
    steps: int,
    dt: float,
    u_in: float = 1.0,
    nu: float = 0.002,
    sharpness: float | None = None,
    alpha_min: float = 1e-3,
) -> MAC:
    """Transient channel flow after introducing a porous cylinder in plug flow.

    Supply (..., 3) physical (cx, cy, radius) parameters on a uniform tube.
    One step uses explicit upwind momentum, implicit Brinkman drag and a
    variable-coefficient pressure solve. The drag factor 1/(1 + dt * kappa)
    multiplies *both* the provisional momentum and the pressure gradient.
    The caller must choose a stable explicit step for advection and viscosity.
    """
    if grid.name != "tube" or grid.profile is not None or not grid.fluid_mask.all():
        raise ValueError("expected a clear tube grid with uniform inflow")
    if steps < 1 or not all(isfinite(v) and v > 0 for v in (dt, u_in, nu)):
        raise ValueError("expected steps >= 1 and positive dt, u_in, nu")
    if geometry.shape[-1:] != (3,) or not geometry.is_floating_point():
        raise ValueError("expected floating-point (..., 3) cylinder parameters")
    geometry = geometry.to(grid.device)
    alpha = differentiable_obstacle_alpha(
        grid, *geometry.unbind(-1), sharpness=sharpness, alpha_min=alpha_min
    )
    ax, ay = collocated_to_mac(torch.stack((alpha, alpha), -3))
    speed = geometry.new_tensor(u_in)
    viscosity = geometry.new_tensor(nu)
    flux = grid.boundary_flux(speed)
    u, v = torch.full_like(ax, u_in), torch.zeros_like(ay)
    oracle = NS2DOracle()
    solver = MaskedEllipticSCF(grid, preconditioner="multigrid")
    us, vs = [], []
    for _ in range(steps):
        du, dv = oracle._rhs((u, v), grid, speed, viscosity)
        predictor = (ax * (u + dt * du), ay * (v + dt * dv))
        (u, v), _ = solver.project(predictor, flux, alpha=alpha)
        us.append(u)
        vs.append(v)
    return torch.stack(us, -3), torch.stack(vs, -3)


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
class ObstacleInversionResult:
    """Fitted cylinder and L-BFGS trial history (cx, cy, radius, probe MSE)."""

    cx: float
    cy: float
    radius: float
    loss: float
    trajectory: tuple[tuple[float, float, float, float], ...]
    evaluations: int


def invert_hidden_obstacle(
    grid: MaskedMACGrid,
    sensors: SparseSensorSpec,
    observations: Tensor,
    *,
    initial: tuple[float, float, float],
    dt: float,
    u_in: float = 1.0,
    nu: float = 0.002,
    sharpness: float | None = None,
    alpha_min: float = 1e-3,
    max_iter: int = 22,
    gradient: Literal["adjoint", "finite_difference"] = "adjoint",
) -> ObstacleInversionResult:
    """Fit a cylinder using only a (time, probes, 2) velocity series.

    Each L-BFGS trial differentiates the entire rollout through the implicit
    Sternheimer adjoint. For benchmarking, the black-box alternative evaluates
    the base and six central-difference perturbations in a single forward batch.
    The evaluation count includes all forward trajectories, including probes
    of the objective during the line search, and excludes adjoint passes.
    """
    if gradient not in ("adjoint", "finite_difference") or max_iter < 1:
        raise ValueError("expected a supported gradient method and positive max_iter")
    if (
        sensors.include_pressure
        or observations.ndim != 3
        or len(observations) == 0
        or observations.shape[1:] != (len(sensors.locations), 2)
        or not observations.isfinite().all()
    ):
        raise ValueError("expected finite velocity series of shape (time, probes, 2)")
    if any(x >= grid.nx or y >= grid.ny for x, y in sensors.locations):
        raise ValueError("sensor outside grid")
    data = observations.detach().to(device=grid.device, dtype=torch.float64)
    widths = data.new_tensor((grid.lx, grid.ly))
    rmax = 0.5 * min(grid.lx, grid.ly)
    guess = data.new_tensor(initial)
    if guess.shape != (3,):
        raise ValueError("expected initial (cx, cy, radius)")
    # Keep all iterates inside the domain without hard clipping the gradient.
    r = guess[2:]
    unit = torch.cat(((guess[:2] - r) / (widths - 2 * r), r / rmax))
    if not ((unit > 0) & (unit < 1)).all():
        raise ValueError("the initial disk must lie strictly within the channel")
    raw = torch.logit(unit).requires_grad_()
    opt = torch.optim.LBFGS(
        [raw],
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-13,
    )
    history = []
    eps = 1e-5
    eye = torch.eye(3, dtype=data.dtype, device=data.device)
    offsets = eps * torch.cat((data.new_zeros((1, 3)), eye, -eye))
    # Normalize the optimizer residual by a typical wake perturbation, while
    # retaining physical velocity-squared units in the reported objective.
    scale = (0.1 * u_in) ** 2

    def decode(z: Tensor) -> Tensor:
        bounded = torch.sigmoid(z)
        radius = rmax * bounded[..., 2:]
        center = radius + (widths - 2 * radius) * bounded[..., :2]
        return torch.cat((center, radius), -1)

    def mse(disk: Tensor) -> Tensor:
        velocity = obstacle_rollout(
            grid,
            disk,
            steps=len(data),
            dt=dt,
            u_in=u_in,
            nu=nu,
            sharpness=sharpness,
            alpha_min=alpha_min,
        )
        return (sensors.sample(velocity) - data).square().mean((-3, -2, -1))

    def closure() -> Tensor:
        if gradient == "adjoint":
            loss = mse(decode(raw))
            (raw.grad,) = torch.autograd.grad(loss / scale, raw)
        else:
            with torch.no_grad():
                values = mse(decode(raw + offsets))
                loss = values[0]
                raw.grad = (values[1:4] - values[4:]) / (2 * eps * scale)
        history.append((*decode(raw.detach()).tolist(), loss.item()))
        return loss.detach() / scale

    opt.step(closure)
    with torch.no_grad():
        disk = decode(raw)
        n = len(history) * (1 if gradient == "adjoint" else len(offsets))
        # Strong Wolfe can restore an earlier trial if the search terminates.
        if tuple(disk.tolist()) != history[-1][:3]:
            history.append((*disk.tolist(), mse(disk).item()))
            n += 1
    return ObstacleInversionResult(*history[-1], tuple(history), n)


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
