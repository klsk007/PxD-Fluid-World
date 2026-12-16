"""Sparse-probe assimilation of operating conditions and smooth obstacle geometry."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, isfinite, pi
from time import perf_counter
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
    geometry: Tensor | None = None,
    *,
    alpha: Tensor | None = None,
    steps: int,
    dt: float,
    u_in: float = 1.0,
    nu: float = 0.002,
    sharpness: float | None = None,
    alpha_min: float = 1e-3,
    return_pressure: bool = False,
) -> MAC | tuple[MAC, Tensor]:
    """Transient channel flow after introducing porous obstacles in plug flow.

    Supply (..., 3) cylinder parameters or (..., nx, ny) cell permeabilities
    on a uniform tube. Optional pressure is impulse / dt at unit density.
    One step uses explicit upwind momentum, implicit Brinkman drag and a
    variable-coefficient pressure solve. The drag factor 1/(1 + dt * kappa)
    multiplies *both* the provisional momentum and the pressure gradient.
    The caller must choose a stable explicit step for advection and viscosity.
    """
    if grid.name != "tube" or grid.profile is not None or not grid.fluid_mask.all():
        raise ValueError("expected a clear tube grid with uniform inflow")
    if steps < 1 or not all(isfinite(v) and v > 0 for v in (dt, u_in, nu)):
        raise ValueError("expected steps >= 1 and positive dt, u_in, nu")
    if (alpha is None) == (geometry is None):
        raise ValueError("supply either geometry or alpha")
    if geometry is not None:
        if geometry.shape[-1:] != (3,) or not geometry.is_floating_point():
            raise ValueError("expected floating-point (..., 3) cylinder parameters")
        alpha = differentiable_obstacle_alpha(
            grid, *geometry.unbind(-1), sharpness=sharpness, alpha_min=alpha_min
        )
    elif (
        not alpha.is_floating_point()
        or alpha.shape[-2:] != (grid.nx, grid.ny)
        or not ((alpha > 0) & (alpha <= 1)).all()
    ):
        raise ValueError("expected (..., nx, ny) floating-point permeability in (0, 1]")
    alpha = alpha.to(grid.device)
    ax, ay = collocated_to_mac(torch.stack((alpha, alpha), -3))
    speed = alpha.new_tensor(u_in)
    viscosity = alpha.new_tensor(nu)
    flux = grid.boundary_flux(speed)
    u, v = torch.full_like(ax, u_in), torch.zeros_like(ay)
    oracle = NS2DOracle()
    solver = MaskedEllipticSCF(grid, preconditioner="multigrid")
    us, vs, pressures = [], [], []
    for _ in range(steps):
        du, dv = oracle._rhs((u, v), grid, speed, viscosity)
        predictor = (ax * (u + dt * du), ay * (v + dt * dv))
        (u, v), impulse = solver.project(predictor, flux, alpha=alpha)
        if return_pressure:
            pressures.append(impulse / dt)
        us.append(u)
        vs.append(v)
    states = torch.stack(us, -3), torch.stack(vs, -3)
    return (states, torch.stack(pressures, -3)) if return_pressure else states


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


def freeform_obstacle_alpha(logits: Tensor, alpha_min: float = 0.02) -> Tensor:
    """Independent bounded cell permeabilities, with optional leading batch axes."""
    if logits.ndim < 2 or not logits.is_floating_point() or not 0 < alpha_min < 1:
        raise ValueError("expected floating-point pixel logits and 0 < alpha_min < 1")
    return alpha_min + (1 - alpha_min) * logits.sigmoid()


@dataclass(frozen=True)
class FreeformTomographyConfig:
    """Unit-density channel, cosine Adam schedule and resolution-normalized penalties.

    Pressure residuals (if present) are converted to impulse and multiplied by
    pressure_weight. The binary penalty ramps from zero over the second half.
    Gradient smoothing is an optimizer preconditioner, never applied to alpha.
    """

    dt: float = 0.21 / 64
    nu: float = 0.002
    u_in: float = 1.0
    alpha_min: float = 0.02
    initial_logit: float = 4.0
    max_iter: int = 180
    lr: float = 1.0
    tv_weight: float = 0.24
    sparse_weight: float = 0.03
    binary_weight: float = 0.6
    tv_epsilon: float = 0.001
    pressure_weight: float = 5.0
    gradient_smoothing: float = 2.5

    def __post_init__(self) -> None:
        positive = (self.dt, self.nu, self.u_in, self.lr, self.tv_epsilon, self.pressure_weight)
        weights = (self.tv_weight, self.sparse_weight, self.binary_weight, self.gradient_smoothing)
        if (
            not all(isfinite(x) and x > 0 for x in positive)
            or not all(isfinite(x) and x >= 0 for x in weights)
            or not isfinite(self.initial_logit)
            or not 0 < self.alpha_min < 1
            or self.max_iter < 1
        ):
            raise ValueError("invalid free-form tomography configuration")


@dataclass(frozen=True)
class FreeformTomographyResult:
    """The last iterate, including one final forward evaluation without an adjoint.

    Optional reference metrics use cell-centered velocities and curl at the
    last time step. The wake is the downstream 3/8 of the channel.
    """

    alpha: Tensor
    mask: Tensor
    velocity: MAC
    initial_velocity: MAC
    loss_history: tuple[float, ...]
    objective_history: tuple[float, ...]
    iou_history: tuple[float, ...]
    iterations: int
    forward_rollouts: int
    backward_rollouts: int
    seconds: float
    iou: float | None = None
    dice: float | None = None
    velocity_rmse: float | None = None
    vorticity_rmse: float | None = None
    wake_velocity_rmse: float | None = None
    wake_vorticity_rmse: float | None = None


def tomography_field(grid: MaskedMACGrid, alpha: Tensor, velocity: MAC) -> Tensor:
    """Stack (permeability, u, v, curl) for a single frame in (x, y) order."""
    u, v = mac_to_collocated(velocity)
    curl = (
        torch.gradient(v, spacing=grid.dx, dim=0)[0] - torch.gradient(u, spacing=grid.dy, dim=1)[0]
    )
    return torch.stack((alpha, u, v, curl))


def _regularizer(alpha: Tensor, config: FreeformTomographyConfig, progress: float) -> Tensor:
    # Forward differences with zero normal derivative on the final row and column.
    dx = torch.nn.functional.pad(alpha.diff(dim=-2), (0, 0, 0, 1))
    dy = torch.nn.functional.pad(alpha.diff(dim=-1), (0, 1))
    tv = torch.sqrt(dx.square() + dy.square() + config.tv_epsilon**2)
    return (
        config.tv_weight * tv.mean()
        + config.sparse_weight * (1 - alpha).mean()
        + config.binary_weight * max(0, 2 * progress - 1) * (alpha * (1 - alpha)).mean()
    )


def _smooth_gradient(grad: Tensor, width: float) -> Tensor:
    def kernel(n: int) -> Tensor:
        pos = torch.arange(n, dtype=grad.dtype, device=grad.device)
        return torch.softmax(-0.5 * ((pos[:, None] - pos) / width).square(), dim=1)

    return kernel(grad.shape[0]) @ grad @ kernel(grad.shape[1]).T


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def invert_freeform_obstacle_field(
    grid: MaskedMACGrid,
    sensors: SparseSensorSpec,
    observations: Tensor,
    *,
    config: FreeformTomographyConfig | None = None,
    true_alpha: Tensor | None = None,
    true_velocity: MAC | None = None,
) -> FreeformTomographyResult:
    """Fit all nx * ny logits from noisy (time, sensors, 2 or 3) data.

    The implicit adjoint differentiates the entire time series. Both reference
    arguments are optional and used only for diagnostics. To avoid recomputing
    the reference trajectory when supplying true_alpha, also pass its final
    frame as true_velocity. Reference simulations are outside the fit timer
    and the reported rollout counts.
    """
    cfg = config or FreeformTomographyConfig()
    shape = grid.nx, grid.ny
    if min(shape) < 2:
        raise ValueError("require at least two cells along each axis")
    if (
        observations.ndim != 3
        or observations.shape[1:] != (len(sensors.locations), 2 + int(sensors.include_pressure))
        or not len(observations)
        or not observations.isfinite().all()
        or any(x >= grid.nx or y >= grid.ny for x, y in sensors.locations)
    ):
        raise ValueError("invalid observations or probe locations")
    data = observations.detach().to(grid.device, torch.float64)
    options = dict(steps=len(data), dt=cfg.dt, nu=cfg.nu, u_in=cfg.u_in)
    scale = data.new_ones(data.shape[-1])
    if sensors.include_pressure:
        scale[-1] = cfg.pressure_weight * cfg.dt
    if true_alpha is not None:
        if true_alpha.shape != shape or not ((true_alpha > 0) & (true_alpha <= 1)).all():
            raise ValueError("expected positive (nx, ny) reference permeability <= 1")
        true_alpha = true_alpha.detach().to(data)
        solid = true_alpha < 0.5
    if true_velocity is not None and (
        len(true_velocity) != 2
        or any(v.shape != m.shape for v, m in zip(true_velocity, grid.interior))
    ):
        raise ValueError("expected a single reference MAC frame")

    _sync(grid.device)
    start = perf_counter()
    logits = data.new_full(shape, cfg.initial_logit, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=cfg.lr, eps=1e-10, betas=(0.9, 0.99))
    losses, objectives, ious = [], [], []
    for i in range(cfg.max_iter + 1):
        progress = i / cfg.max_iter
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(i < cfg.max_iter):
            alpha = freeform_obstacle_alpha(logits, cfg.alpha_min)
            out = obstacle_rollout(
                grid, alpha=alpha, return_pressure=sensors.include_pressure, **options
            )
            states, pressure = out if sensors.include_pressure else (out, None)
            error = (sensors.sample(states, pressure) - data) * scale
            loss = error.square().mean()
            objective = loss + _regularizer(alpha, cfg, progress)
        if i == 0:
            initial_velocity = tuple(v[-1].detach().clone() for v in states)
        losses.append(loss.detach())
        objectives.append(objective.detach())
        if true_alpha is not None:
            mask = alpha.detach() < 0.5
            union = (mask | solid).sum()
            ious.append(torch.where(union > 0, (mask & solid).sum().double() / union, 1.0))
        if i == cfg.max_iter:
            break
        (grad,) = torch.autograd.grad(objective, logits)
        if cfg.gradient_smoothing:
            grad = _smooth_gradient(grad, cfg.gradient_smoothing * (1 - progress) + 0.45)
        logits.grad = grad
        optimizer.param_groups[0]["lr"] = cfg.lr * (0.52 + 0.48 * cos(pi * progress))
        optimizer.step()
    _sync(grid.device)
    seconds = perf_counter() - start
    velocity = tuple(v[-1].clone() for v in states)
    history = tuple(torch.stack(ious).tolist()) if ious else ()
    metrics = {}
    if true_alpha is not None:
        metrics.update(iou=history[-1], dice=2 * history[-1] / (1 + history[-1]))
        if true_velocity is None:
            reference = obstacle_rollout(grid, alpha=true_alpha, **options)
            true_velocity = tuple(v[-1] for v in reference)
    if true_velocity is not None:
        truth = tuple(v.detach().to(data) for v in true_velocity)
        delta = tuple(v - w for v, w in zip(velocity, truth))
        error = tomography_field(grid, alpha, delta)[1:]
        for prefix, start_x in (("", 0), ("wake_", 5 * grid.nx // 8)):
            metrics[prefix + "velocity_rmse"] = error[:2, start_x:].square().mean().sqrt().item()
            metrics[prefix + "vorticity_rmse"] = error[2, start_x:].square().mean().sqrt().item()
    return FreeformTomographyResult(
        alpha=alpha,
        mask=alpha < 0.5,
        velocity=velocity,
        initial_velocity=initial_velocity,
        loss_history=tuple(torch.stack(losses).tolist()),
        objective_history=tuple(torch.stack(objectives).tolist()),
        iou_history=history,
        iterations=cfg.max_iter,
        forward_rollouts=cfg.max_iter + 1,
        backward_rollouts=cfg.max_iter,
        seconds=seconds,
        **metrics,
    )


def _measure_gradient(device: torch.device, fn) -> tuple[Tensor, float, int | None]:
    """Synchronized wall time and incremental peak live CUDA tensor storage."""
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
    start = perf_counter()
    result = fn()
    _sync(device)
    ms = 1000 * (perf_counter() - start)
    peak = torch.cuda.max_memory_allocated(device) - base if device.type == "cuda" else None
    return result, ms, peak


def benchmark_adjoint_vs_fd_gradient(
    grid: MaskedMACGrid,
    num_params_list: tuple[int, ...] = (3, 16, 64, 256, 1024, 4096),
    *,
    steps: int = 5,
    dt: float | None = None,
    batch_size: int = 64,
    seed: int = 2026,
) -> list[dict]:
    """Time one gradient of transient sparse-probe velocity MSE per method and P.

    P=3 uses a physical disk. Square P uses bilinearly upsampled pixel logits
    (direct pixels at full resolution). All methods fit the same clean synthetic
    probe series. The FD measurement includes one base rollout and both signs
    of *every* perturbation. Warm-up and data generation are outside the counts.
    """
    from math import isqrt

    if (
        batch_size < 1
        or steps < 1
        or any(p < 1 or (p != 3 and isqrt(p) ** 2 != p) for p in num_params_list)
    ):
        raise ValueError("expected positive steps, batch size and square P or P=3")
    if dt is None:
        dt = 0.21 * min(grid.dx, grid.dy)
    options = dict(steps=steps, dt=dt, alpha_min=0.02)
    device = grid.device
    rng = torch.Generator().manual_seed(seed)
    sensors = SparseSensorSpec(
        tuple(
            (int(x * grid.nx), int(y * grid.ny))
            for x in (0.27, 0.39, 0.48, 0.66)
            for y in (0.26, 0.45, 0.49, 0.55, 0.65, 0.72)
        )
    )
    lengths = torch.tensor(
        (grid.lx, grid.ly, min(grid.lx, grid.ly)), device=device, dtype=torch.float64
    )
    disk = lengths * lengths.new_tensor([0.34, 0.46, 0.12])
    target = sensors.sample(obstacle_rollout(grid, disk, **options))

    def mse(params: Tensor) -> Tensor:
        if params.shape[-1] == 3:
            states = obstacle_rollout(grid, params, **options)
        else:
            side = isqrt(params.shape[-1])
            logits = params.reshape(-1, 1, side, side)
            if (side, side) != (grid.nx, grid.ny):
                logits = torch.nn.functional.interpolate(
                    logits, size=(grid.nx, grid.ny), mode="bilinear", align_corners=False
                )
            alpha = freeform_obstacle_alpha(logits.reshape(*params.shape[:-1], grid.nx, grid.ny))
            states = obstacle_rollout(grid, alpha=alpha, **options)
        return (sensors.sample(states) - target).square().mean((-3, -2, -1))

    def adjoint(base: Tensor) -> Tensor:
        z = base.detach().requires_grad_()
        return torch.autograd.grad(mse(z), z)[0]

    def fd_batch(base: Tensor, eps: float, begin: int, end: int) -> Tensor:
        # Row 0 is unperturbed. Rows 1,2 give +,- for pixel zero, and so on.
        idx = torch.arange(begin, end, device=device)
        trials = base.expand(end - begin, -1).clone()
        cols = ((idx - 1).clamp_min(0) // 2).unsqueeze(1)
        signs = (2 * (idx % 2) - 1) * (idx != 0)
        trials.scatter_add_(1, cols, eps * signs.to(base).unsqueeze(1))
        return mse(trials)

    def finite_difference(base: Tensor, eps: float) -> Tensor:
        count = 2 * base.numel() + 1
        values = torch.cat(
            [
                fd_batch(base, eps, i, min(i + batch_size, count))
                for i in range(0, count, batch_size)
            ]
        )
        return (values[1::2] - values[2::2]) / (2 * eps)

    rows = []
    for p in num_params_list:
        if p == 3:
            base = lengths * lengths.new_tensor([0.31, 0.51, 0.105])
            eps = 1e-6 * min(grid.dx, grid.dy) * min(grid.nx, grid.ny)
        else:
            base = 2.0 + 0.25 * torch.randn(p, generator=rng, dtype=torch.float64).to(device)
            # A large step can switch a donor-cell upwind stencil at a face
            # whose transverse velocity is nearly zero.
            eps = 1e-5
        # Exercise the same scalar and batched kernels once before timing.
        adjoint(base)
        fd_batch(base, eps, 0, min(batch_size, 2 * p + 1))
        exact, adj_ms, adj_mem = _measure_gradient(device, lambda: adjoint(base))
        fd, fd_ms, fd_mem = _measure_gradient(device, lambda: finite_difference(base, eps))
        check = torch.randperm(p, generator=rng)[:16].to(device)
        error = exact - fd
        rows.append(
            dict(
                num_params=p,
                parameterization="disk" if p == 3 else "pixel_logits",
                adjoint_ms=adj_ms,
                fd_ms=fd_ms,
                speedup=fd_ms / adj_ms,
                relative_error=(error.norm() / fd.norm()).item(),
                subset_indices=check.tolist(),
                subset_relative_error=(error[check].norm() / fd[check].norm()).item(),
                max_abs_error=error.abs().max().item(),
                epsilon=eps,
                adjoint_forward=1,
                adjoint_backward=1,
                fd_forward=2 * p + 1,
                fd_backward=0,
                fd_batches=(2 * p + batch_size) // batch_size,
                adjoint_peak_bytes=adj_mem,
                fd_peak_bytes=fd_mem,
            )
        )
    return rows
