"""Sharp-wall and porous incompressible MAC dynamics with stage projections."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Literal

import torch
from torch import Tensor

from .elliptic_scf import MaskedEllipticSCF
from .geometry import MAC, MaskedMACGrid, collocated_to_mac, mac_to_collocated

AdvectionScheme = Literal["legacy", "upwind", "muscl"]


@dataclass(frozen=True)
class NS2DConfig:
    """Sharp-wall RK2 defaults to MUSCL. An explicit upwind_fraction alone
    selects the legacy stencil, preserving older blended-stencil calls.
    """

    dt: float = 0.01
    upwind_fraction: float | None = None
    preconditioner: Literal["jacobi", "multigrid"] = "jacobi"
    advection_scheme: AdvectionScheme | None = None

    def __post_init__(self) -> None:
        if self.advection_scheme is None:
            scheme = "muscl" if self.upwind_fraction is None else "legacy"
            object.__setattr__(self, "advection_scheme", scheme)
        if self.upwind_fraction is None:
            object.__setattr__(self, "upwind_fraction", 1.0)
        if not isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive")
        if not 0 <= self.upwind_fraction <= 1:
            raise ValueError("upwind_fraction must be in [0, 1]")
        if self.advection_scheme not in ("legacy", "upwind", "muscl"):
            raise ValueError("expected advection_scheme='legacy', 'upwind' or 'muscl'")


def _half_slope(dm: Tensor, dp: Tensor, h: float) -> Tensor:
    """Smooth van Albada reconstruction from two undivided differences.

    The regularization scales as h³ to avoid clipping smooth extrema while
    shrinking faster than the squared differences on a nonzero gradient.
    """
    eps = (2 * h) ** 3
    return 0.5 * (dm + dp) * (dm * dp + eps) / (dm.square() + dp.square() + 2 * eps)


def _flux(speed: Tensor, left: Tensor, right: Tensor) -> Tensor:
    """One shared, smoothly upwinded interface flux for both adjacent volumes."""
    dissipation = (speed.square() + 1e-12).sqrt()
    return 0.5 * (speed * (left + right) - dissipation * (right - left))


def _transport_divergence(
    q: Tensor,
    transverse: Tensor,
    active: Tensor,
    dx: float,
    dy: float,
    left: Tensor,
    right: Tensor,
    bottom: Tensor,
    top: Tensor,
    muscl: bool,
) -> Tensor:
    """Flux divergence on the dual volumes surrounding the q faces.

    The normal advecting velocity lives at pressure centers, the transverse
    one at corners. Normal boundaries carry q². Tangential inlet velocity
    is zero and the outlet uses the same extrapolation as diffusion.
    """
    ql, qr = q[..., :-1, :], q[..., 1:, :]
    qb, qt = q[..., :-1], q[..., 1:]
    sx = 0.5 * (ql + qr)
    sy = torch.cat(
        (
            transverse[..., :1, :],
            0.5 * (transverse[..., :-1, :] + transverse[..., 1:, :]),
            transverse[..., -1:, :],
        ),
        dim=-2,
    )
    if muscl:
        hx = _half_slope(q - left, right - q, dx) * active
        hy = _half_slope(q - bottom, top - q, dy)
        ql, qr = ql + hx[..., :-1, :], qr - hx[..., 1:, :]
        qb, qt = qb + hy[..., :-1], qt - hy[..., 1:]
    fx = _flux(sx, ql, qr)
    fy = _flux(sy[..., 1:-1], qb, qt) * (active[..., :-1] & active[..., 1:])
    fx = torch.cat((q[..., :1, :].square(), fx, q[..., -1:, :].square()), dim=-2)
    edge = 0.5 * sy[..., -1:] * (q[..., -1:] + top[..., -1:])
    fy = torch.cat((torch.zeros_like(edge), fy, edge), dim=-1)
    return fx.diff(dim=-2) / dx + fy.diff(dim=-1) / dy


def _momentum_rate(
    normal: Tensor,
    transverse: Tensor,
    active: Tensor,
    dx: float,
    dy: float,
    nu: Tensor,
    upwind: float,
    upper_ghost: Tensor,
    advection_scheme: AdvectionScheme = "legacy",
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

    if advection_scheme != "legacy":
        advect = _transport_divergence(
            u, transverse, active, dx, dy, left, right, bottom, top, advection_scheme == "muscl"
        )
        return nu * ((left - 2 * u + right) / dx**2 + (bottom - 2 * u + top) / dy**2) - advect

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
        scheme = self.config.advection_scheme
        du = _momentum_rate(u, v, ~grid.solid[0], grid.dx, grid.dy, nu, upwind, top, scheme)
        dv = _momentum_rate(
            v.transpose(-2, -1),
            u.transpose(-2, -1),
            ~grid.solid[1].T,
            grid.dy,
            grid.dx,
            nu,
            upwind,
            right.transpose(-2, -1),
            scheme,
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


def occupancy(alpha: Tensor, alpha_min: float = 0.01) -> Tensor:
    """Convert the time-independent geometry field to solid fraction χ."""
    if not 0 < alpha_min < 1:
        raise ValueError("expected 0 < alpha_min < 1")
    return (1 - alpha) / (1 - alpha_min)


def solid_mask(alpha: Tensor, alpha_min: float = 0.01) -> Tensor:
    """Use the same inclusive half-coverage threshold as restricted sharp truth."""
    return occupancy(alpha, alpha_min) >= 0.5


def brinkman_drag(
    alpha: Tensor, kappa_max: float = 1e5, power: float = 3.0, alpha_min: float = 0.01
) -> Tensor:
    """Physical drag rate κ, in inverse time units, independent of dt."""
    if not (isfinite(kappa_max) and kappa_max >= 0 and isfinite(power) and power >= 1):
        raise ValueError("expected finite kappa_max >= 0 and power >= 1")
    return kappa_max * occupancy(alpha, alpha_min).pow(power)


def substep_alpha(kappa: Tensor, dt: float) -> Tensor:
    """Diagonal implicit velocity response over the specified stage duration."""
    if not isfinite(dt) or dt <= 0:
        raise ValueError("expected finite positive substep duration")
    return (1 + dt * kappa).reciprocal()


class BrinkmanIMEXRK2:
    """One differentiable trial of the ARS(2,2,2) porous MAC scheme.

    Advection, viscosity and the optional learned rate are explicit. Drag
    and pressure are implicit with identical SDIRK diagonals γ. The last
    stage is the new solution and the drag stability function tends to zero
    for arbitrarily stiff solids. Construct a new instance after each update
    of conditions or geometry. A trial has no evolving predictor history, so
    checkpoint replay can reuse its projection plan.
    """

    gamma = 1 - 1 / sqrt(2)
    delta = 1 - 1 / (2 * gamma)

    def __init__(
        self,
        grid: MaskedMACGrid,
        cond: Tensor,
        alpha: Tensor,
        dt: float,
        *,
        alpha_min: float = 0.01,
        kappa_max: float = 1e5,
        power: float = 3.0,
        advection_scheme: AdvectionScheme = "muscl",
        project: bool = True,
        correction: Callable[[MAC], MAC] | None = None,
        solver: MaskedEllipticSCF | None = None,
    ):
        if cond.shape[-1:] != (6,) or not (cond.isfinite().all() & (cond[..., 1:3] > 0).all()):
            raise ValueError("expected six finite condition values with positive rho and mu")
        if (
            not alpha.is_floating_point()
            or alpha.shape[-2:] != (grid.nx, grid.ny)
            or not ((alpha >= alpha_min - torch.finfo(alpha.dtype).eps) & (alpha <= 1)).all()
        ):
            raise ValueError("expected floating (..., nx, ny) geometry alpha in [alpha_min, 1]")
        self.grid = grid.to(alpha.device)
        self.solver = solver or MaskedEllipticSCF(
            self.grid, preconditioner="multigrid", face_average="harmonic"
        )
        if self.solver.grid is not self.grid or self.solver.face_average != "harmonic":
            raise ValueError("supply a harmonic solver for the same grid")
        self.oracle = NS2DOracle(NS2DConfig(dt=dt, advection_scheme=advection_scheme))
        self.dt, self.project, self.correction = dt, project, correction
        batch = torch.broadcast_shapes(cond.shape[:-1], alpha.shape[:-2])
        self.cond = cond.to(alpha).expand(*batch, 6)
        self.alpha = alpha
        self.speed, rho, mu = self.cond[..., :3].unbind(-1)
        self.nu = (mu / rho)[..., None, None]
        self.flux = self.grid.boundary_flux(self.speed)
        self.kappa = brinkman_drag(alpha, kappa_max, power, alpha_min)
        self.alpha_sub = substep_alpha(self.kappa, self.gamma * dt)
        self.plan = self.solver.prepare(self.alpha_sub) if project else None
        # Harmonic averaging of alpha_sub in the pressure solve is exactly
        # equivalent to averaging κ before division in the momentum update.
        kx, ky = collocated_to_mac(torch.stack((self.kappa, self.kappa), -3))
        self.face_alpha = substep_alpha(kx, self.gamma * dt), substep_alpha(ky, self.gamma * dt)

    def initial_state(self) -> MAC:
        """Project imposed flux with the same geometry field on every time grid."""
        zeros = self.grid.zeros(*self.cond.shape[:-1], dtype=self.alpha.dtype)
        plan = self.solver.prepare(self.alpha)
        return self.solver.project(zeros, self.flux, self.alpha, plan=plan)[0]

    def _explicit(self, state: MAC) -> MAC:
        du, dv = self.oracle._rhs(state, self.grid, self.speed, self.nu)
        if self.correction is not None:
            cu, cv = self.correction(state)
            du, dv = du + cu, dv + cv
        return du, dv

    def _implicit(self, u: Tensor, v: Tensor) -> tuple[MAC, Tensor | None]:
        ax, ay = self.face_alpha
        trial = ax * u, ay * v
        if not self.project:
            return self.grid.enforce_bc(trial, self.flux), None
        return self.solver.project(trial, self.flux, self.alpha_sub, plan=self.plan)

    def step(self, state: MAC, *, return_pressure: bool = False) -> MAC | tuple[MAC, Tensor]:
        """Advance by dt, optionally returning the last implicit stage pressure."""
        if return_pressure and not self.project:
            raise ValueError("the unconstrained baseline has no pressure solve")
        u, v = self.grid.enforce_bc(state, self.flux)
        fu, fv = self._explicit((u, v))
        h = self.gamma * self.dt
        ru, rv = u + h * fu, v + h * fv
        (yu, yv), _ = self._implicit(ru, rv)
        gu, gv = self._explicit((yu, yv))
        # The implied first-stage rate includes both drag and pressure:
        # γ dt G(Y) = Y - (u + γ dt F(u)).
        b = (1 - self.gamma) / self.gamma
        d = self.delta
        new, impulse = self._implicit(
            u + self.dt * (d * fu + (1 - d) * gu) + b * (yu - ru),
            v + self.dt * (d * fv + (1 - d) * gv) + b * (yv - rv),
        )
        if return_pressure:
            return new, impulse * self.cond[..., 1, None, None] / h
        return new
