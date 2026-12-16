"""Compatible finite-volume pressure projection and its implicit adjoint.

For prescribed-face lift f, A = -D alpha G, solve A p = -D f and return
u = f - alpha G p. The pressure is an impulse. The factor of two at a
pressure outlet corresponds to the half-cell dual volume of a boundary face.
"""

from __future__ import annotations

from fractions import Fraction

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


class MaskedEllipticSCF:
    """Batched Jacobi-PCG projection, differentiable in fluxes and cell alpha."""

    def __init__(self, grid: MaskedMACGrid, *, max_iter: int | None = None):
        self.grid = grid
        self.max_iter = max_iter if max_iter is not None else max(64, 2 * grid.nx * grid.ny)
        if self.max_iter < 1:
            raise ValueError("max_iter must be positive")

    def _gauge(self, p: Tensor) -> Tensor:
        for region in self.grid.closed_regions:
            p = p - region * (_dot(p, region) / region.sum())
        return p

    def _pcg(self, rhs: Tensor, weights: MAC) -> Tensor:
        """Solve each RHS independently, freezing converged batch entries."""
        grid = self.grid
        kx, ky = weights[0] / grid.dx**2, weights[1] / grid.dy**2
        diagonal = kx[..., 1:, :] + kx[..., :-1, :] + ky[..., 1:] + ky[..., :-1]
        inv_diag = torch.where(diagonal > 0, diagonal.reciprocal(), 0.0)

        def action(p: Tensor) -> Tensor:
            x = kx * pad(p, (0, 0, 1, 1)).diff(dim=-2)
            y = ky * pad(p, (1, 1)).diff(dim=-1)
            # Only outlet faces can contribute to nonfluid cells.
            return -(x.diff(dim=-2) + y.diff(dim=-1)) * grid.fluid_mask

        residual = self._gauge(rhs * grid.fluid_mask)
        target = 3e-14 + 4 * torch.finfo(rhs.dtype).eps * residual.abs().amax(_SPATIAL, True)
        pressure = torch.zeros_like(residual)
        direction = residual * inv_diag
        rz = _dot(residual, direction)
        for iteration in range(self.max_iter + 1):
            active = residual.abs().amax(_SPATIAL, True) > target
            if not active.any():
                if not residual.isfinite().all():
                    raise RuntimeError("Non-finite residual in pressure solve")
                return self._gauge(pressure)
            if iteration == self.max_iter:
                break
            ad = action(direction)
            step = torch.where(active, rz / _dot(direction, ad), 0.0)
            pressure = pressure + step * direction
            residual = residual - step * ad
            z = residual * inv_diag
            new_rz = _dot(residual, z)
            direction = z + torch.where(active, new_rz / rz, 0.0) * direction
            rz = new_rz
        raise RuntimeError(f"PCG failed to converge in {self.max_iter} iterations")

    def project(
        self,
        velocity: MAC,
        bc_flux: MAC | None = None,
        alpha: Tensor | float | None = None,
    ) -> tuple[MAC, Tensor]:
        """Return projected MAC velocity and pressure impulse.

        Input components must share batch shape, precision and device. Boundary
        values broadcast over batch dimensions. Use (..., 1, 1) for per-sample
        scalar alpha. Closed regions require balanced prescribed normal flux.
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
        ux, uy, p = _SternheimerMaskedProjection.apply(
            x.expand(*batch, grid.nx + 1, grid.ny),
            y.expand(*batch, grid.nx, grid.ny + 1),
            *weights,
            self,
        )
        return (ux, uy), p

    __call__ = project


class _SternheimerMaskedProjection(torch.autograd.Function):
    """Save the fixed point and coefficients only, independent of iteration count."""

    @staticmethod
    def forward(ctx, x: Tensor, y: Tensor, ax: Tensor, ay: Tensor, solver: MaskedEllipticSCF):
        grid = solver.grid
        # Double accumulation limits cancellation in the Laplacian and reductions.
        weights = (ax.double(), ay.double())

        def correct(u: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            dp = solver._pcg(-grid.divergence((u, v)), weights)
            gx, gy = _ungated_gradient(dp, grid)
            return u - weights[0] * gx, v - weights[1] * gy, dp

        u, v, p = correct(x.double(), y.double())
        if x.dtype == torch.float32 or max(grid.nx, grid.ny) > 16:
            # Correct the residual in flux space, before folding dp into p.
            u, v, dp = correct(u.to(x).double(), v.to(y).double())
            p = p + dp
        ctx.solver = solver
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
        adjoint = solver._pcg(rhs, (ax, ay))
        gx, gy = _ungated_gradient(adjoint, grid)
        dx, dy = hx + gx, hy + gy
        px, py = _ungated_gradient(p, grid)
        return dx.to(hx), dy.to(hy), (-dx * px).to(hx), (-dy * py).to(hy), None
