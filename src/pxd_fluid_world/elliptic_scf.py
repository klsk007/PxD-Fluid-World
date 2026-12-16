"""Compatible finite-volume pressure projection and its implicit adjoint.

For prescribed-face lift f, A = -D alpha G, solve A p = -D f and return
u = f - alpha G p. The pressure is an impulse. The factor of two at a
pressure outlet corresponds to the half-cell dual volume of a boundary face.
"""

from __future__ import annotations

from fractions import Fraction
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


def _face_weights(a: Tensor, grid: MaskedMACGrid) -> MAC:
    # This is alpha * (1 on interior, 2 on outlet, 0 elsewhere).
    # Use the sole adjacent cell value on outlet faces.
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

    def build(self, dx: float, dy: float, depth: int = 0) -> None:
        nx, ny = self.mask.shape
        # Semi-coarsen only in the stiff direction for slender channels.
        sx = 2 if nx % 2 == 0 and nx >= 4 and dx <= 2 * dy else 1
        sy = 2 if ny % 2 == 0 and ny >= 4 and dy <= 2 * dx else 1
        if depth == 2 or sx * sy == 1:
            if depth and nx * ny <= 1024:
                self._factor_coarse()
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
        self.coarse.build(dx * sx, dy * sy, depth + 1)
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
        restricted = self.restrict_scale * (rhs - self.action(z))
        if self.px is not None:
            restricted = self.px.T @ restricted
        if self.py is not None:
            restricted = restricted @ self.py
        z = z + self.scale * self._prolong(self.coarse.cycle(restricted))
        return z + self.smooth * (rhs - self.action(z))


_uniform_levels: WeakKeyDictionary[MaskedMACGrid, _Level] = WeakKeyDictionary()


def _uniform_level(grid: MaskedMACGrid) -> _Level:
    """Reuse the unit-coefficient cycle while its grid remains alive."""
    level = _uniform_levels.get(grid)
    if level is None:
        ones = torch.ones_like(grid.fluid_mask, dtype=torch.float64)
        ax, ay = _face_weights(ones, grid)
        level = _Level(ax / grid.dx**2, ay / grid.dy**2, grid.fluid_mask)
        level.build(grid.dx, grid.dy)
        # Semi-coarsening may leave a rectangle too large for a dense inverse.
        bottom = level
        while bottom.coarse is not None:
            bottom = bottom.coarse
        if bottom is not level and bottom.mask.numel() > 1024 and grid.fluid_mask.all():
            bottom._factor_separable()
        _uniform_levels[grid] = level
    return level


class MaskedEllipticSCF:
    """Batched PCG projection, differentiable in fluxes and cell alpha."""

    def __init__(
        self,
        grid: MaskedMACGrid,
        *,
        max_iter: int | None = None,
        preconditioner: Literal["jacobi", "multigrid"] = "jacobi",
    ):
        self.grid = grid
        if preconditioner not in ("jacobi", "multigrid"):
            raise ValueError("Expected 'jacobi' or 'multigrid' preconditioner")
        self.preconditioner = preconditioner
        self.last_iters = self.last_refinement_iters = 0
        self.max_iter = max_iter if max_iter is not None else max(64, 2 * grid.nx * grid.ny)
        if self.max_iter < 1:
            raise ValueError("max_iter must be positive")

    def _gauge(self, p: Tensor) -> Tensor:
        for region in self.grid.closed_regions:
            p = p - region * (_dot(p, region) / region.sum())
        return p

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
        direction = precond.cycle(residual)
        rz = _dot(residual, direction)
        for iteration in range(self.max_iter + 1):
            active = residual.abs().amax(_SPATIAL, True) > target
            if not active.any():
                if not residual.isfinite().all():
                    raise RuntimeError("Non-finite residual in pressure solve")
                return self._gauge(pressure), iteration
            if iteration == self.max_iter:
                break
            ad = level.action(direction)
            step = torch.where(active, rz / _dot(direction, ad), 0.0)
            pressure = pressure + step * direction
            residual = self._gauge(residual - step * ad)
            z = precond.cycle(residual)
            new_rz = _dot(residual, z)
            direction = z + torch.where(active, new_rz / rz, 0.0) * direction
            rz = new_rz
        raise RuntimeError(f"PCG failed to converge in {self.max_iter} iterations")

    def project(
        self,
        velocity: MAC,
        bc_flux: MAC | None = None,
        alpha: Tensor | float | None = None,
        p_init: Tensor | None = None,
    ) -> tuple[MAC, Tensor]:
        """Return projected MAC velocity and pressure impulse.

        Input components must share batch shape, precision and device. Boundary
        values broadcast over batch dimensions. Use (..., 1, 1) for per-sample
        scalar alpha. Closed regions require balanced prescribed normal flux.
        p_init is an optional impulse guess. The implicit derivative does not
        depend on this guess, so gradients never cross the warm-start history.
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
        a = torch.as_tensor(1.0 if alpha is None else alpha, dtype=x.dtype, device=x.device)
        if not (torch.isfinite(a) & (a > 0)).all():
            raise ValueError("alpha must be finite and strictly positive")
        weights = _face_weights(a.expand(*batch, grid.nx, grid.ny), grid)
        if p_init is not None:
            p_init = p_init.detach().to(grid.device).expand(*batch, grid.nx, grid.ny)
        ux, uy, p = _SternheimerMaskedProjection.apply(
            x.expand(*batch, grid.nx + 1, grid.ny),
            y.expand(*batch, grid.nx, grid.ny + 1),
            *weights,
            self,
            p_init,
            a.ndim == 0 or a.shape[-2:] == (1, 1),
        )
        return (ux, uy), p

    __call__ = project


class _SternheimerMaskedProjection(torch.autograd.Function):
    """Save the fixed point and coefficients only, independent of iteration count."""

    @staticmethod
    def forward(ctx, x, y, ax, ay, solver, p_init, uniform):
        grid = solver.grid
        # Double accumulation limits cancellation in the Laplacian and reductions.
        weights = (ax.double(), ay.double())

        level = _Level(weights[0] / grid.dx**2, weights[1] / grid.dy**2, grid.fluid_mask)
        precond = level
        if solver.preconditioner == "multigrid":
            # A spatially constant positive factor cancels in PCG. Its actual
            # value is still used in the action and both implicit derivatives.
            if uniform:
                precond = _uniform_level(grid)
            else:
                level.build(grid.dx, grid.dy)

        def correct(u, v, guess=None):
            dp, count = solver._pcg(-grid.divergence((u, v)), level, precond, guess)
            gx, gy = _ungated_gradient(dp, grid)
            return u - weights[0] * gx, v - weights[1] * gy, dp, count

        u, v, p, solver.last_iters = correct(x.double(), y.double(), p_init)
        solver.last_refinement_iters = 0
        if x.dtype == torch.float32 or max(grid.nx, grid.ny) > 16:
            # Correct the residual in flux space, before folding dp into p.
            u, v, dp, solver.last_refinement_iters = correct(u.to(x).double(), v.to(y).double())
            p = p + dp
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
        adjoint, _ = solver._pcg(rhs, ctx.level, ctx.precond)
        gx, gy = _ungated_gradient(adjoint, grid)
        dx, dy = hx + gx, hy + gy
        px, py = _ungated_gradient(p, grid)
        return dx.to(hx), dy.to(hy), (-dx * px).to(hx), (-dy * py).to(hy), None, None, None
