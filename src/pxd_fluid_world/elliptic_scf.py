"""Compatible finite-volume pressure projection and its implicit adjoint.

For prescribed-face lift f, A = -D alpha G, solve A p = -D f and return
u = f - alpha G p. The pressure is an impulse. The factor of two at a
pressure outlet corresponds to the half-cell dual volume of a boundary face.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from time import perf_counter
from typing import Literal
from weakref import WeakKeyDictionary

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable
from torch.nn.functional import pad

from .geometry import MAC, MaskedMACGrid

_SPATIAL = (-2, -1)


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(_SPATIAL, keepdim=True)


def _ungated_gradient(p: Tensor, grid: MaskedMACGrid) -> MAC:
    """Apply -D^T, including prescribed boundary faces in the adjoint."""
    return (
        pad(p, (0, 0, 1, 1)).diff(dim=-2) / grid.dx,
        pad(p, (1, 1)).diff(dim=-1) / grid.dy,
    )


def _face_weights(a: Tensor, grid: MaskedMACGrid, harmonic: bool = False) -> MAC:
    # This is alpha * (1 on interior, 2 on outlet, 0 elsewhere).
    # Use the sole adjacent cell value on outlet faces.
    if harmonic:
        # Reciprocal of the mean resistance, retaining the outlet half-volume.
        resistance = _face_weights(a.reciprocal(), grid)
        return tuple(
            torch.where(r > 0, (1 + 3 * outlet) / r.clamp_min(torch.finfo(r.dtype).tiny), 0.0)
            for r, outlet in zip(resistance, grid.outlet)
        )
    a = a.masked_fill(~grid.fluid_mask, 0.0)
    x, y = pad(a, (0, 0, 1, 1)), pad(a, (1, 1))
    return (
        (x[..., 1:, :] + x[..., :-1, :]) * (0.5 * grid.interior[0] + 2 * grid.outlet[0]),
        (y[..., 1:] + y[..., :-1]) * (0.5 * grid.interior[1] + 2 * grid.outlet[1]),
    )


def _round_conservatively(u: Tensor, v: Tensor, grid: MaskedMACGrid) -> MAC:
    """Round a streamfunction before differencing on commensurate grids.

    Independent rounding of four faces can cost several ulps divided by h.
    A common binary quantum for the two *fluxes* lets these errors cancel.
    Keep ordinary rounding if the grid ratio would cost too many bits, or if
    prescribed data / an internal port makes this representation less accurate.
    """
    x, y = u.float(), v.float()
    ratio = Fraction(grid.dx / grid.dy).limit_denominator(8)
    if ratio.numerator > 8 or abs(float(ratio) - grid.dx / grid.dy) > 1e-14:
        return x, y
    error = grid.divergence((x, y)).abs().amax(_SPATIAL, True)
    if (error < 1e-6).all():
        return x, y
    # psi is in horizontal velocity units. Include nonzero bottom flux.
    bottom = pad(v[..., :, :1].cumsum(-2), (0, 0, 1, 0))
    psi = pad(u.cumsum(-1), (1, 0)) - float(ratio) * bottom
    peak = torch.maximum(u.abs().amax(_SPATIAL, True), v.abs().amax(_SPATIAL, True))
    quantum = torch.exp2(torch.frexp(peak).exponent.double() - 24)
    spacing = quantum * ratio.numerator
    rounded_psi = (psi / spacing).round() * spacing
    # Respect a prescribed left profile. Distribute any rounding of its net
    # flux over the inlet instead of accumulating it at the last inlet cell.
    inlet = pad(grid.dirichlet[0][0].double().cumsum(-1), (1, 0))
    delta = psi[..., 0, :] - rounded_psi[..., 0, :]
    rounded_psi[..., 0, :] += delta - delta[..., -1:] * (inlet / inlet[-1].clamp_min(1))
    rounded = grid.enforce_bc(
        (
            rounded_psi.diff(dim=-1).float(),
            (-rounded_psi.diff(dim=-2) / float(ratio)).float(),
        ),
        (x, y),
    )
    better = grid.divergence(rounded).abs().amax(_SPATIAL, True) < error
    close = ((u - rounded[0]).abs().amax(_SPATIAL, True) <= 8 * quantum) & (
        (v - rounded[1]).abs().amax(_SPATIAL, True) <= 8 * quantum
    )
    use = (error >= 1e-6) & better & close
    return torch.where(use, rounded[0], x), torch.where(use, rounded[1], y)


class XLSCFState:
    """Extended-Lagrangian auxiliary impulse history for a single rollout.

    The first converged impulse initializes both auxiliary time levels (zero
    auxiliary velocity). No iteration or history is part of the adjoint.
    """

    def __init__(self, omega_sq: float = 1.0):
        if not 0 < omega_sq < 4:
            raise ValueError("omega_sq must be in (0, 4)")
        self.omega_sq = omega_sq
        self.reset()

    def reset(self) -> None:
        self._prev: Tensor | None = None
        self._next: Tensor | None = None

    def step_predict(self) -> Tensor | None:
        return self._next

    def update(self, p_star: Tensor) -> None:
        p = p_star.detach()
        if self._next is None:
            self._next = self._prev = p.clone()
            return
        if p.shape != self._next.shape:
            raise ValueError("Reset the XL history before changing grid or batch size")
        current = self._next
        self._next = 2 * current - self._prev + self.omega_sq * (p - current)
        self._prev = current


def _interpolation(n: int, reference: Tensor) -> Tensor:
    """Cell-centered linear interpolation, constant extension at edges."""
    fine = torch.arange(n, device=reference.device, dtype=reference.dtype)
    coarse = torch.arange(n // 2, device=reference.device, dtype=reference.dtype)
    interp = (1 - (fine[:, None] * 0.5 - 0.25 - coarse).abs()).clamp_min(0)
    return interp / interp.sum(-1, True)


class _Level:
    """Level of a symmetric geometric V-cycle for the masked flux operator."""

    def __init__(self, kx: Tensor, ky: Tensor, mask: Tensor):
        self.kx, self.ky, self.mask = kx, ky, mask
        self.diagonal = kx[..., 1:, :] + kx[..., :-1, :] + ky[..., 1:] + ky[..., :-1]
        self.inv_diag = torch.where(self.diagonal > 0, self.diagonal.reciprocal(), 0.0)
        self.coarse: _Level | None = None
        self.inverse: Tensor | None = None
        self.separable: tuple[Tensor, Tensor, Tensor] | None = None

    def action(self, p: Tensor) -> Tensor:
        x = self.kx * pad(p, (0, 0, 1, 1)).diff(dim=-2)
        y = self.ky * pad(p, (1, 1)).diff(dim=-1)
        return -(x.diff(dim=-2) + y.diff(dim=-1)) * self.mask

    def build(self, dx: float, dy: float, nu: int = 1) -> None:
        nx, ny = self.mask.shape
        self.nu = nu
        if nx * ny <= 256:
            self._factor_coarse()
            return
        # Semi-coarsen only in the stiff direction for slender channels.
        sx = 2 if nx % 2 == 0 and nx >= 4 and dx <= 2 * dy else 1
        sy = 2 if ny % 2 == 0 and ny >= 4 and dy <= 2 * dx else 1
        if sx * sy == 1:
            return
        self.smooth = (2 / 3) * self.inv_diag * self.mask
        self.px = _interpolation(nx, self.kx) if sx == 2 else None
        self.py = _interpolation(ny, self.ky) if sy == 2 else None
        mx, my = nx // sx, ny // sy
        # Average conductances across each aggregate face and rescale by h^-2.
        kx = self.kx[..., ::sx, :].unflatten(-1, (my, sy)).mean(-1) / sx**2
        ky = self.ky[..., :, ::sy].unflatten(-2, (mx, sx)).mean(-2) / sy**2
        mask = self.mask.reshape(mx, sx, my, sy).any((1, 3))
        self.coarse = _Level(kx, ky, mask)
        self.coarse.build(dx * sx, dy * sy, nu)
        # Normalize interpolation on the support of the coarse fluid, then
        # use its exact transpose (times a positive cell-volume factor).
        self.scale = self.mask / self._prolong(mask.to(kx)).clamp_min(1e-8)
        self.restrict_scale = self.scale / (sx * sy)

    def _factor_coarse(self) -> None:
        """Small dense coarse solve. A shift regularizes Neumann components."""
        ny = self.mask.shape[1]
        diagonal = self.diagonal.flatten(-2)
        # A pocket wholly inside one aggregate can have no coarse faces.
        # Use an identity there when the entire coarse operator vanishes.
        peak = diagonal.amax(-1, True)
        shift = torch.where(peak > 0, 1e-6 * peak, 1.0)
        matrix = torch.diag_embed(torch.where(self.mask.flatten(), diagonal + shift, 1.0))
        x = -(self.kx[..., 1:-1, :] * (self.mask[1:] & self.mask[:-1])).flatten(-2)
        y = -pad(self.ky[..., 1:-1] * (self.mask[:, 1:] & self.mask[:, :-1]), (0, 1))
        y = y.flatten(-2)[..., :-1]
        for offset, values in ((ny, x), (1, y)):
            matrix.diagonal(offset, -2, -1).copy_(values)
            matrix.diagonal(-offset, -2, -1).copy_(values)
        inv = torch.linalg.inv_ex(matrix).inverse
        self.inverse = 0.5 * (inv + inv.mT)

    def _factor_separable(self) -> None:
        """Fast diagonalization when A = Ax ⊗ I + I ⊗ Ay on a rectangle."""
        # Even on an empty rectangle a partial pressure outlet breaks separability.
        x, y = self.kx[:, 0], self.ky[0, :]
        if not torch.equal(self.kx, x[:, None].expand_as(self.kx)):
            return
        if not torch.equal(self.ky, y[None, :].expand_as(self.ky)):
            return

        def modes(faces: Tensor) -> tuple[Tensor, Tensor]:
            diagonal = torch.diag(faces[1:] + faces[:-1])
            upper = torch.diag(-faces[1:-1], 1)
            return torch.linalg.eigh(diagonal + upper + upper.T)

        lx, qx = modes(x)
        ly, qy = modes(y)
        shift = 1e-6 * self.diagonal.max()
        self.separable = qx, qy, (lx[:, None] + ly + shift).reciprocal()

    def _prolong(self, p: Tensor) -> Tensor:
        if self.px is not None:
            p = self.px @ p
        if self.py is not None:
            p = p @ self.py.T
        return p

    def cycle(self, rhs: Tensor) -> Tensor:
        if self.inverse is not None:
            flat = rhs.flatten(-2).unsqueeze(-1)
            return (self.inverse @ flat).view_as(rhs) * self.mask
        if self.separable is not None:
            qx, qy, inv = self.separable
            return qx @ ((qx.T @ rhs @ qy) * inv) @ qy.T
        if self.coarse is None:
            return rhs * self.inv_diag
        # Pre/post weighted Jacobi are transposes in the symmetric V-cycle.
        z = self.smooth * rhs
        for _ in range(1, self.nu):
            z = z + self.smooth * (rhs - self.action(z))
        restricted = self.restrict_scale * (rhs - self.action(z))
        if self.px is not None:
            restricted = self.px.T @ restricted
        if self.py is not None:
            restricted = restricted @ self.py
        z = z + self.scale * self._prolong(self.coarse.cycle(restricted))
        for _ in range(self.nu):
            z = z + self.smooth * (rhs - self.action(z))
        return z


_uniform_levels: WeakKeyDictionary[MaskedMACGrid, dict[int, _Level]] = WeakKeyDictionary()


def _uniform_level(grid: MaskedMACGrid, nu: int) -> tuple[_Level, bool]:
    """Reuse the unit-coefficient cycle while its grid remains alive."""
    cache = _uniform_levels.setdefault(grid, {})
    level = cache.get(nu)
    built = level is None
    if level is None:
        ones = torch.ones_like(grid.fluid_mask, dtype=torch.float64)
        ax, ay = _face_weights(ones, grid)
        level = _Level(ax / grid.dx**2, ay / grid.dy**2, grid.fluid_mask)
        level.build(grid.dx, grid.dy, nu)
        # Semi-coarsening may leave a rectangle too large for a dense inverse.
        bottom = level
        while bottom.coarse is not None:
            bottom = bottom.coarse
        if bottom.mask.numel() > 256 and grid.fluid_mask.all():
            bottom._factor_separable()
        cache[nu] = level
    return level, built


@dataclass(frozen=True, eq=False)
class ProjectionPlan:
    """Coefficient snapshot for one fixed-alpha trial, including its adjoints.

    The hierarchy has no autograd history. Each use connects the cached face
    coefficients directly to the original alpha, even after checkpoint replay.
    A new trial (including a line search) must prepare its own plan.
    """

    _solver: MaskedEllipticSCF
    _source: Tensor | float | None
    _version: int | None
    _weights: MAC
    _level: _Level
    _precond: _Level

    @property
    def level_shapes(self) -> tuple[tuple[int, int], ...]:
        level, shapes = self._precond, []
        while level is not None:
            shapes.append(tuple(level.mask.shape))
            level = level.coarse
        return tuple(shapes)

    def face_weights(self) -> MAC:
        """Differentiable, read-only pressure weights, doubled on outlets."""
        a = self._source
        if isinstance(a, Tensor):
            if self._version is not None and a._version != self._version:
                raise ValueError("alpha changed in place. Prepare a new projection plan.")
            if a.requires_grad and torch.is_grad_enabled():
                return _PlanWeights.apply(a, self)
        return self._weights


class _PlanWeights(torch.autograd.Function):
    """Pull back cached arithmetic or harmonic face means onto cell alpha."""

    @staticmethod
    def forward(ctx, alpha, plan):
        ctx.plan = plan
        ctx.save_for_backward(alpha)
        # A fresh view per use keeps grad_fn off the shared coefficient storage.
        return tuple(w.view_as(w) for w in plan._weights)

    @staticmethod
    @once_differentiable
    def backward(ctx, dx, dy):
        (a,) = ctx.saved_tensors
        plan = ctx.plan
        grid = plan._solver.grid
        harmonic = plan._solver.face_average == "harmonic"
        grads = []
        for d, w, interior, outlet in zip((dx, dy), plan._weights, grid.interior, grid.outlet):
            if harmonic:
                d = d * w.square() / (1 + 3 * outlet)
            grads.append(d * (0.5 * interior + 2 * outlet))
        x, y = grads
        da = (x[..., 1:, :] + x[..., :-1, :] + y[..., 1:] + y[..., :-1]) * grid.fluid_mask
        if harmonic:
            da = da / a.to(da).square()
        return da.sum_to_size(a.shape).to(a), None


def _cycle_buffers(level: _Level):
    """Only these cycle tensors depend on the trial's coefficient values."""
    while level is not None:
        yield level.kx
        yield level.ky
        if level.inverse is not None:
            yield level.inverse
        elif level.coarse is None:
            yield level.inv_diag
        else:
            yield level.smooth
        level = level.coarse


class _CudaBlock:
    """Capture a PCG block into private scratch space on the solver's device.

    Grid topology, interpolation and mask scales are static. Coefficients,
    coarse inverses and the full PCG state are copied in for each new solve.
    No saved autograd outputs may alias the graph's overwritten scratch space.
    """

    def __init__(self, solver, level, precond, steps, state):
        device = solver.grid.device
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            self.inputs = tuple(x.clone() for x in state)
            # Uniform preconditioning is grid-only and can be shared as-is.
            self.level = deepcopy(level)
            self.precond = self.level if precond is level else precond
            args = self.level, self.precond, steps, self.inputs
            solver._block(*args)  # warm the side stream, including cuBLAS
            self.graph = torch.cuda.CUDAGraph()
            self.graph.capture_begin()
            try:
                self.outputs = solver._block(*args)
            finally:
                self.graph.capture_end()
        torch.cuda.current_stream(device).wait_stream(stream)

    def load(self, level):
        for dest, source in zip(_cycle_buffers(self.level), _cycle_buffers(level), strict=True):
            dest.copy_(source)

    def run(self, state):
        for dest, source in zip(self.inputs, state):
            dest.copy_(source)
        self.graph.replay()
        return self.outputs


class MaskedEllipticSCF:
    """Batched PCG projection, differentiable in fluxes and cell alpha."""

    def __init__(
        self,
        grid: MaskedMACGrid,
        *,
        max_iter: int | None = None,
        preconditioner: Literal["jacobi", "multigrid"] = "jacobi",
        check_interval: int = 8,
        nu: int = 1,
        face_average: Literal["arithmetic", "harmonic"] = "arithmetic",
        profile: bool = False,
        cuda_graphs: bool = False,
    ):
        self.grid = grid
        if preconditioner not in ("jacobi", "multigrid"):
            raise ValueError("Expected 'jacobi' or 'multigrid' preconditioner")
        self.preconditioner = preconditioner
        if face_average not in ("arithmetic", "harmonic"):
            raise ValueError("Expected 'arithmetic' or 'harmonic' face averaging")
        if not all(isinstance(v, int) and v > 0 for v in (nu, check_interval)):
            raise ValueError("nu and check_interval must be positive integers")
        self.face_average = face_average
        self.nu, self.check_interval = nu, check_interval
        self.profile = profile
        self.cuda_graphs = cuda_graphs and grid.device.type == "cuda"
        self._graphs: dict[tuple, _CudaBlock] = {}
        self.reset_timings()
        self.last_iters = self.last_refinement_iters = self.last_adjoint_iters = 0
        self.max_iter = max_iter if max_iter is not None else max(64, 2 * grid.nx * grid.ny)
        if self.max_iter < 1:
            raise ValueError("max_iter must be positive")

    def reset_timings(self) -> None:
        self.timings = dict(
            mg_setup_ms=0.0, primary_pcg_ms=0.0, refinement_ms=0.0, adjoint_pcg_ms=0.0
        )
        self.setup_count = self.mg_setup_count = self.graph_replays = 0

    @contextmanager
    def _timer(self, name):
        """Opt-in synchronized wall time. Never synchronize here in production."""
        if not self.profile:
            yield
            return
        gpu = self.grid.device.type == "cuda"
        if gpu:
            torch.cuda.synchronize(self.grid.device)
        start = perf_counter()
        yield
        if gpu:
            torch.cuda.synchronize(self.grid.device)
        self.timings[name] += (perf_counter() - start) * 1000

    @torch.no_grad()
    def prepare(self, alpha: Tensor | float | None = None) -> ProjectionPlan:
        """Build once per fixed coefficient. A scalar shares the unit MG cycle."""
        grid = self.grid
        with self._timer("mg_setup_ms"):
            a = torch.as_tensor(
                1.0 if alpha is None else alpha, dtype=torch.float64, device=grid.device
            )
            if alpha is not None and not (torch.isfinite(a) & (a > 0)).all():
                raise ValueError("alpha must be finite and strictly positive")
            uniform = a.ndim == 0 or a.shape[-2:] == (1, 1)
            cells = a.expand(*a.shape[:-2], grid.nx, grid.ny)
            ax, ay = _face_weights(cells, grid, self.face_average == "harmonic")
            level = _Level(ax / grid.dx**2, ay / grid.dy**2, grid.fluid_mask)
            precond = level
            self.setup_count += 1
            if self.preconditioner == "multigrid":
                if uniform:
                    # A spatially constant positive factor cancels in PCG.
                    precond, built = _uniform_level(grid, self.nu)
                    self.mg_setup_count += int(built)
                else:
                    level.build(grid.dx, grid.dy, self.nu)
                    self.mg_setup_count += 1
            version = None
            if isinstance(alpha, Tensor) and not alpha.is_inference():
                version = alpha._version
            return ProjectionPlan(self, alpha, version, (ax, ay), level, precond)

    def _gauge(self, p: Tensor) -> Tensor:
        for region in self.grid.closed_regions:
            p = p - region * (_dot(p, region) / region.sum())
        return p

    def _block(self, level: _Level, precond: _Level, steps: int, state):
        """PCG recurrence with all per-sample stopping decisions on device."""
        pressure, residual, direction, rz, active, target = state
        flags = []
        for _ in range(steps):
            ad = level.action(direction)
            # A zero RHS or an already converged sample may have rz = d.Ad = 0.
            # Mask before division so even the unselected branch stays finite.
            step = torch.where(active, rz, 0.0) / torch.where(active, _dot(direction, ad), 1.0)
            pressure = pressure + step * direction
            residual = self._gauge(residual - step * ad)
            active = active & (residual.abs().amax(_SPATIAL, True) > target)
            flags.append(active)
            z = precond.cycle(residual)
            new_rz = _dot(residual, z)
            beta = torch.where(active, new_rz, 0.0) / torch.where(active, rz, 1.0)
            direction = z + beta * direction
            rz = new_rz
        # Active sets decrease monotonically. Their sum over steps records
        # the exact final iteration, irrespective of padding in the last block.
        count = torch.stack(flags).flatten(1).any(1).sum()
        return (pressure, residual, direction, rz, active, target), count

    def _pcg(
        self, rhs: Tensor, level: _Level, precond: _Level, p_init: Tensor | None = None
    ) -> tuple[Tensor, int]:
        """Solve each RHS independently, freezing converged batch entries."""
        grid = self.grid
        residual = self._gauge(rhs * grid.fluid_mask)
        target = 3e-14 + 4 * torch.finfo(rhs.dtype).eps * residual.abs().amax(_SPATIAL, True)
        pressure = torch.zeros_like(residual)
        if p_init is not None:
            pressure = self._gauge(p_init.double().masked_fill(~grid.fluid_mask, 0.0))
            residual = self._gauge(residual - level.action(pressure))
        active = residual.abs().amax(_SPATIAL, True) > target
        iteration = 0
        if active.any():
            direction = precond.cycle(residual)
            state = (pressure, residual, direction, _dot(residual, direction), active, target)
            block = None
            if self.cuda_graphs and self.max_iter >= self.check_interval:
                stream = torch.cuda.current_stream(grid.device)
                key = (
                    stream.cuda_stream,
                    residual.shape,
                    level.kx.shape,
                    level is precond,
                    self.preconditioner,
                    self.nu,
                    self.check_interval,
                )
                try:
                    block = self._graphs.get(key)
                    if block is None:
                        block = _CudaBlock(self, level, precond, self.check_interval, state)
                        self._graphs[key] = block
                    else:
                        block.load(level)
                except RuntimeError as error:
                    warnings.warn(
                        f"CUDA capture unavailable, using eager PCG: {error}", stacklevel=2
                    )
                    self.cuda_graphs = False
                    block = None
            for start in range(0, self.max_iter, self.check_interval):
                steps = min(self.check_interval, self.max_iter - start)
                if block is not None and steps == self.check_interval:
                    state, count = block.run(state)
                    self.graph_replays += 1
                else:
                    state, count = self._block(level, precond, steps, state)
                remaining = int(count)
                if remaining < steps:
                    iteration = start + remaining + 1
                    pressure, residual = state[:2]
                    if block is not None:
                        pressure = pressure.clone()
                    break
            else:
                raise RuntimeError(f"PCG failed to converge in {self.max_iter} iterations")
        if not residual.isfinite().all():
            raise RuntimeError("Non-finite residual in pressure solve")
        return self._gauge(pressure), iteration

    def project(
        self,
        velocity: MAC,
        bc_flux: MAC | None = None,
        alpha: Tensor | float | None = None,
        p_init: Tensor | None = None,
        *,
        plan: ProjectionPlan | None = None,
    ) -> tuple[MAC, Tensor]:
        """Return projected MAC velocity and pressure impulse.

        Input components must share batch shape, precision and device. Boundary
        values broadcast over batch dimensions. Use (..., 1, 1) for per-sample
        scalar alpha. Closed regions require balanced prescribed normal flux.
        p_init is an optional impulse guess. The implicit derivative does not
        depend on this guess, so gradients never cross the warm-start history.
        Pass plan=prepare(alpha) to reuse coefficients. With a plan, alpha can
        be omitted or must be the original tensor (including its version).
        """
        grid = self.grid
        x, y = velocity
        if x.dtype not in (torch.float32, torch.float64) or y.dtype != x.dtype:
            raise TypeError("MAC velocities must both be float32 or both float64")
        if x.device != grid.device or y.device != grid.device:
            raise ValueError("Move the grid and velocities to the same device")
        if (
            x.shape[-2:] != grid.interior[0].shape
            or y.shape[-2:] != grid.interior[1].shape
            or x.shape[:-2] != y.shape[:-2]
        ):
            raise ValueError("Expected matching MAC velocity shapes")
        if bc_flux is not None:
            bc_flux = (bc_flux[0].to(x), bc_flux[1].to(y))
        x, y = grid.enforce_bc(velocity, bc_flux)
        batch = torch.broadcast_shapes(x.shape[:-2], y.shape[:-2])
        for region in grid.closed_regions:
            # Sum only boundary fluxes, avoiding cancellation of large interior velocities.
            normal = x * grid.dirichlet[0], y * grid.dirichlet[1]
            source = grid.divergence(normal) * region
            imbalance = source.sum(_SPATIAL).abs()
            scale = source.abs().sum(_SPATIAL)
            if (imbalance > 8 * torch.finfo(x.dtype).eps * scale).any():
                raise ValueError("Unbalanced prescribed flux in a closed fluid region")
        if plan is None:
            plan = self.prepare(alpha)
        elif plan._solver is not self:
            raise ValueError("Projection plan belongs to another solver")
        elif alpha is not None and alpha is not plan._source:
            if (
                isinstance(alpha, Tensor)
                or isinstance(plan._source, Tensor)
                or alpha != plan._source
            ):
                raise ValueError("Projection plan was prepared for a different alpha")
        weights = plan.face_weights()
        batch = torch.broadcast_shapes(batch, weights[0].shape[:-2])
        if p_init is not None:
            p_init = p_init.detach().to(grid.device).expand(*batch, grid.nx, grid.ny)
        ux, uy, p = _SternheimerMaskedProjection.apply(
            x.expand(*batch, grid.nx + 1, grid.ny),
            y.expand(*batch, grid.nx, grid.ny + 1),
            *weights,
            self,
            p_init,
            plan,
        )
        return (ux, uy), p

    __call__ = project

    def _trial_stage(self):
        """Optional pair of detached warm starts, tied to one projection's autograd node."""
        return None


class _SternheimerMaskedProjection(torch.autograd.Function):
    """Save the fixed point and coefficients only, independent of iteration count."""

    @staticmethod
    def forward(ctx, x, y, ax, ay, solver, p_init, plan):
        grid = solver.grid
        # Double accumulation limits cancellation in the Laplacian and reductions.
        weights = ax, ay
        level, precond = plan._level, plan._precond

        def correct(u, v, guess=None, rhs=None):
            if rhs is None:
                rhs = -grid.divergence((u, v))
            dp, count = solver._pcg(rhs, level, precond, guess)
            gx, gy = _ungated_gradient(dp, grid)
            return u - weights[0] * gx, v - weights[1] * gy, dp, count

        ctx.stage = solver._trial_stage()
        rhs = None
        if ctx.stage is not None:
            if p_init is not None:
                raise ValueError("The trial accelerator owns both initial guesses")
            rhs = -grid.divergence((x.double(), y.double()))
            p_init = ctx.stage.guess("forward", rhs, level)
        with solver._timer("primary_pcg_ms"):
            u, v, p, solver.last_iters = correct(x.double(), y.double(), p_init, rhs)
        solver.last_refinement_iters = 0
        if x.dtype == torch.float32 or max(grid.nx, grid.ny) > 16:
            # Correct the residual in flux space, before folding dp into p.
            with solver._timer("refinement_ms"):
                u, v, dp, solver.last_refinement_iters = correct(u.to(x).double(), v.to(y).double())
                p = p + dp
        if ctx.stage is not None:
            ctx.stage.record("forward", p, solver.last_iters, solver.last_refinement_iters)
        ctx.solver = solver
        ctx.level = level
        ctx.precond = precond
        ctx.save_for_backward(p, *weights)
        if x.dtype == torch.float32:
            u, v = _round_conservatively(u, v, grid)
        return u.to(x), v.to(y), p.to(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, hx: Tensor, hy: Tensor, q: Tensor):
        p, ax, ay = ctx.saved_tensors
        solver = ctx.solver
        grid = solver.grid
        # For output cotangents (h,q), A lambda = q + D (weights * h).
        rhs = q.double() + grid.divergence((ax * hx, ay * hy))
        guess = None if ctx.stage is None else ctx.stage.guess("adjoint", rhs, ctx.level)
        with solver._timer("adjoint_pcg_ms"):
            adjoint, solver.last_adjoint_iters = solver._pcg(rhs, ctx.level, ctx.precond, guess)
        if ctx.stage is not None:
            ctx.stage.record("adjoint", adjoint, solver.last_adjoint_iters)
        gx, gy = _ungated_gradient(adjoint, grid)
        dx, dy = hx + gx, hy + gy
        px, py = _ungated_gradient(p, grid)
        return dx.to(hx), dy.to(hy), -dx * px, -dy * py, None, None, None
