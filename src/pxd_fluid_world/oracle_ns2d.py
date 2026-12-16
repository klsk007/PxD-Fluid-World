"""Differentiable, projected midpoint integration of the incompressible MAC equations."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import torch
from torch import Tensor

from .elliptic_scf import MaskedEllipticSCF
from .geometry import MAC, MaskedMACGrid, mac_to_collocated


@dataclass(frozen=True)
class NS2DConfig:
    """Explicit time step and fraction of first-order upwinding in the advection stencil."""

    dt: float = 0.01
    upwind_fraction: float = 1.0
    preconditioner: Literal["jacobi", "multigrid"] = "jacobi"

    def __post_init__(self) -> None:
        if not isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive")
        if not 0 <= self.upwind_fraction <= 1:
            raise ValueError("upwind_fraction must be in [0, 1]")


def _momentum_rate(
    normal: Tensor,
    transverse: Tensor,
    active: Tensor,
    dx: float,
    dy: float,
    nu: Tensor,
    upwind: float,
    upper_ghost: Tensor,
) -> Tensor:
    """Evaluate -u·grad(u) + nu Laplacian(u) on faces normal to the first axis.

    The second velocity component uses this same stencil with the axes swapped.
    Prescribed normal velocities are already present on their MAC faces. Tangential
    no-slip uses odd reflection at half-grid walls, including immersed obstacles.
    """
    u = normal
    left = torch.cat((u[..., :1, :], u[..., :-1, :]), dim=-2)
    right = torch.cat((u[..., 1:, :], u[..., -1:, :]), dim=-2)
    bottom = torch.where(active[..., :-1], u[..., :-1], -u[..., 1:])
    top = torch.where(active[..., 1:], u[..., 1:], -u[..., :-1])
    bottom = torch.cat((-u[..., :1], bottom), dim=-1)
    top = torch.cat((top, upper_ghost), dim=-1)

    # Interpolate the four neighboring transverse faces to each normal face.
    center = 0.5 * (transverse[..., :-1] + transverse[..., 1:])
    v = torch.cat(
        (center[..., :1, :], 0.5 * (center[..., :-1, :] + center[..., 1:, :]), center[..., -1:, :]),
        dim=-2,
    )
    # Donor-cell upwinding adds |speed| * spacing / 2 to the diffusion.
    advect = u * (right - left) / (2 * dx) + v * (top - bottom) / (2 * dy)
    diffuse_x = (nu + 0.5 * upwind * u.abs() * dx) * (left - 2 * u + right) / dx**2
    diffuse_y = (nu + 0.5 * upwind * v.abs() * dy) * (bottom - 2 * u + top) / dy**2
    return diffuse_x + diffuse_y - advect


class NS2DOracle:
    """MAC Navier–Stokes reference with pressure projection at both RK2 stages.

    The caller chooses a stable explicit step. A conservative starting point is
    dt * (max|u| / dx + max|v| / dy + 2 nu (dx^-2 + dy^-2)) < 1.
    Conditions have trailing order (u_bc, rho, mu, Re, lx, ly).
    """

    def __init__(self, config: NS2DConfig | None = None):
        self.config = config or NS2DConfig()

    def initial_state(self, cond: Tensor, grid: MaskedMACGrid) -> MAC:
        """Project a quiescent interior with the specified normal boundary flux."""
        grid = grid.to(cond.device)
        flux = grid.boundary_flux(cond[..., 0])
        return MaskedEllipticSCF(grid, preconditioner=self.config.preconditioner).project(
            flux, flux
        )[0]

    def _rhs(self, velocity: MAC, grid: MaskedMACGrid, speed: Tensor, nu: Tensor) -> MAC:
        u, v = velocity
        # At the moving lid (u_wall = speed), linear interpolation gives
        # (u_ghost + u_inside) / 2 = speed. Use a zero normal derivative for v at outflow.
        top = -u[..., -1:]
        if grid.name == "cavity":
            lid = grid.drive_profile(speed)
            if grid.profile is not None:
                lid = torch.cat(
                    (lid[..., :1, :], 0.5 * (lid[..., :-1, :] + lid[..., 1:, :]), lid[..., -1:, :]),
                    dim=-2,
                )
            top = top + 2 * lid
        out = grid.outlet[0][-1]
        open_edge = torch.cat((out[:1], out[:-1] & out[1:], out[-1:]))
        right = torch.where(open_edge, v[..., -1:, :], -v[..., -1:, :])
        upwind = self.config.upwind_fraction
        du = _momentum_rate(u, v, ~grid.solid[0], grid.dx, grid.dy, nu, upwind, top)
        dv = _momentum_rate(
            v.transpose(-2, -1),
            u.transpose(-2, -1),
            ~grid.solid[1].T,
            grid.dy,
            grid.dx,
            nu,
            upwind,
            right.transpose(-2, -1),
        )
        return du, dv.transpose(-2, -1)

    def step(
        self,
        u_mac: MAC,
        cond: Tensor,
        grid: MaskedMACGrid,
        dt: float | None = None,
        *,
        return_pressure: bool = False,
    ) -> MAC | tuple[MAC, Tensor]:
        """Take one midpoint step, optionally returning the pressure in physical units."""
        dt = self.config.dt if dt is None else dt
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        cond = cond.to(u_mac[0])
        if cond.shape[-1] != 6 or not cond.isfinite().all() or (cond[..., 1:3] <= 0).any():
            raise ValueError("expected six finite condition values with positive rho and mu")
        grid = grid.to(u_mac[0].device)
        speed, rho, mu = cond[..., :3].unbind(-1)
        flux = grid.boundary_flux(speed)
        u, v = grid.enforce_bc(u_mac, flux)
        nu = (mu / rho)[..., None, None]
        alpha = rho.reciprocal()[..., None, None]
        solver = MaskedEllipticSCF(grid, preconditioner=self.config.preconditioner)
        du, dv = self._rhs((u, v), grid, speed, nu)
        half, _ = solver.project((u + 0.5 * dt * du, v + 0.5 * dt * dv), flux, alpha)
        du, dv = self._rhs(half, grid, speed, nu)
        updated, impulse = solver.project((u + dt * du, v + dt * dv), flux, alpha)
        if return_pressure:
            return updated, impulse / dt
        return updated

    def rollout(
        self,
        u0_mac: MAC,
        cond: Tensor,
        grid: MaskedMACGrid,
        steps: int,
        dt: float | None = None,
        *,
        return_pressure: bool = False,
    ) -> MAC | tuple[MAC, Tensor]:
        """Stack the post-step states on axis -3, excluding the initial state."""
        if steps < 1:
            raise ValueError("steps must be positive")
        state = u0_mac
        us, vs, pressures = [], [], []
        for _ in range(steps):
            state, p = self.step(state, cond, grid, dt, return_pressure=True)
            us.append(state[0])
            vs.append(state[1])
            if return_pressure:
                pressures.append(p)
        velocity = torch.stack(us, -3), torch.stack(vs, -3)
        if return_pressure:
            return velocity, torch.stack(pressures, -3)
        return velocity

    @staticmethod
    def diagnostics(velocity: MAC, grid: MaskedMACGrid) -> dict[str, Tensor]:
        """Per-frame integrals per unit density and the maximum absolute divergence.

        Kinetic energy uses cell centers. Enstrophy uses interior dual cells whose
        four surrounding pressure cells are fluid, excluding wall vorticity.
        """
        u, v = velocity
        grid = grid.to(u.device)
        fluid = grid.fluid_mask
        dual = fluid[1:, 1:] & fluid[1:, :-1] & fluid[:-1, 1:] & fluid[:-1, :-1]
        speed2 = mac_to_collocated(velocity).square().sum(dim=-3)
        omega = v[..., 1:-1].diff(dim=-2) / grid.dx - u[..., 1:-1, :].diff(dim=-1) / grid.dy
        half_area = 0.5 * grid.dx * grid.dy
        return {
            "kinetic_energy": half_area * (speed2 * fluid).sum((-2, -1)),
            "enstrophy": half_area * (omega.square() * dual).sum((-2, -1)),
            "divergence_linf": grid.divergence(velocity).abs().amax((-2, -1)),
        }
