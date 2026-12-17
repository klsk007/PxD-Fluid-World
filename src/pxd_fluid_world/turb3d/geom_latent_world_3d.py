"""Pure-latent MAC dynamics around stationary obstacles.

The first three channels store the *upper* staggered faces of every coarse
cell. The missing lower planes are fixed boundary conditions. One geometry
context can serve any number of training windows and either model. Only the
encoder and terminal decoder touch fine-grid fields.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._tomography3d import invert_freeform_3d_obstacle
from .elliptic_scf_3d import MaskedEllipticSCF3D, ProjectionPlan3D
from .geom3d import XYZ, cell_velocity, geometry_features

__all__ = [
    "Geometry3DContext",
    "PxD3DGeomLatentWorldModel",
    "Unconstrained3DGeomBaseline",
    "invert_freeform_3d_obstacle",
]


@dataclass(frozen=True)
class Geometry3DContext:
    spacing: float
    inlet: float
    nu: float
    fluid: Tensor
    features: Tensor
    drag: Tensor
    solver: MaskedEllipticSCF3D
    plan: ProjectionPlan3D
    fine_solver: MaskedEllipticSCF3D
    fine_plan: ProjectionPlan3D
    ghost_sign: Tensor
    ghost_value: Tensor
    fixed: Tensor
    trace: Tensor


def _upper(faces: XYZ) -> Tensor:
    u, v, w = faces
    return torch.stack((u[1:], v[:, 1:], w[:, :, 1:]))


def _unpack(q: Tensor, inlet: float) -> XYZ:
    u, v, w = q.unbind()
    return (
        F.pad(u, (0, 0, 0, 0, 1, 0), value=inlet),
        F.pad(v, (0, 0, 1, 0)),
        F.pad(w, (1, 0)),
    )


def _restrict(state: XYZ) -> Tensor:
    """Area average the 4×4 coincident subfaces, preserving integrated flux."""
    u, v, w = state
    return torch.cat(
        (
            F.avg_pool3d(u[4::4][None], (1, 4, 4)),
            F.avg_pool3d(v[:, 4::4][None], (4, 1, 4)),
            F.avg_pool3d(w[:, :, 4::4][None], (4, 4, 1)),
        )
    )


def _ghost(q: Tensor, ctx: Geometry3DContext) -> Tensor:
    halo = F.pad(q[None], (1,) * 6, mode="replicate")[0]
    return halo * ctx.ghost_sign + ctx.ghost_value


def _prolong(q: Tensor, ctx: Geometry3DContext) -> XYZ:
    """Trilinear transfer at staggered coordinates with odd tangential ghosts."""
    halo = _ghost(q, ctx)
    fine = F.interpolate(halo[None], scale_factor=4, mode="trilinear", align_corners=False)[0]
    faces = []
    for i, component in enumerate(fine):
        # Along the face normal sample halfway between fine cell centers.
        view = [slice(4, -4)] * 3
        view[i] = slice(1, -5)
        strip = component[tuple(view)]
        n = strip.size(i) - 1
        face = 0.5 * (strip.narrow(i, 0, n) + strip.narrow(i, 1, n))
        if i == 0:
            edge = torch.full_like(face[:1], ctx.inlet)
            face = torch.cat((edge, face[1:-1], edge))
        faces.append(face)
    return tuple(faces)


def _sgs_rate(q: Tensor, viscosity: Tensor) -> Tensor:
    """Divergence of shared edge fluxes in cell units.

    No SGS exchange through the exterior. Suppress the last normal edge
    leading to a prescribed degree of freedom. Thus -<q,rate> equals a sum
    of squared jumps times edge viscosities, nonnegative in the PxD arm.
    """
    rate = 0
    for i in range(3):
        d = i + 1
        n = q.size(d) - 1
        mu = (viscosity.narrow(d, 0, n) + viscosity.narrow(d, 1, n)) * 0.5
        flux = mu * q.diff(dim=d)
        flux[i].select(i, -1).zero_()
        rate = rate + F.pad(flux, (0, 0) * (2 - i) + (1, 1)).diff(dim=d)
    return rate


def _transport(q: Tensor, ctx: Geometry3DContext) -> Tensor:
    """Centered staggered advection with partial donor-cell stabilization."""
    halo = _ghost(q, ctx)
    # edge[i,j] is component j interpolated to the upper j edge of
    # component i's dual volume. The same edge serves the adjacent volume.
    edge = 0.5 * (
        halo[:, :-1, :-1, :-1]
        + torch.stack((halo[:, 1:, :-1, :-1], halo[:, :-1, 1:, :-1], halo[:, :-1, :-1, 1:]))
    )
    rate = 0
    for j in range(3):
        prev, nxt = [slice(1, -1)] * 3, [slice(1, -1)] * 3
        prev[j], nxt[j] = slice(None, -2), slice(2, None)
        left = q - halo[(slice(None), *prev)]
        right = halo[(slice(None), *nxt)] - q
        lo = [slice(1, None)] * 3
        lo[j] = slice(None, -1)
        a, b = edge[(slice(None), j, *lo)], edge[:, j, 1:, 1:, 1:]
        rate = rate + (ctx.nu / ctx.spacing) * (right - left)
        rate = rate - 0.5 * ((a + 0.5 * a.abs()) * left + (b - 0.5 * b.abs()) * right)
    return rate / ctx.spacing


class PxD3DGeomLatentWorldModel(nn.Module):
    """64× fewer spatial sites, with learned memory and a coarse MAC core.

    Use one geometry per call. Velocities have the input precision, while
    neural layers run in the parameter dtype. Choose a macro interval that
    respects the explicit transport and diffusion CFL on the coarse grid.
    """

    constrained = True

    def __init__(self, channels: int = 12, *, device=None):
        super().__init__()
        if channels <= 3:
            raise ValueError("Need at least one subgrid memory channel")
        self.channels = channels
        self.encoder = nn.Sequential(
            nn.Conv3d(6 + 8, 16, 1, device=device),
            nn.SiLU(),
            nn.Conv3d(16, channels - 3, 3, padding=1, device=device),
            nn.Tanh(),
        )
        self.closure = nn.Sequential(
            nn.Conv3d(channels + 8, 16, 3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(16, channels, 1, device=device),
        )
        self.decoder = nn.Sequential(
            nn.Conv3d(channels + 8, 16, 3, padding=1, device=device),
            nn.SiLU(),
            nn.Conv3d(16, 3, 1, device=device),
        )
        nn.init.normal_(self.decoder[-1].weight, std=0.01)
        nn.init.zeros_(self.decoder[-1].bias)

    @torch.no_grad()
    def prepare(self, phi: Tensor, *, inlet: float = 1.0, nu: float = 0.001) -> Geometry3DContext:
        """Freeze both pressure hierarchies and all static geometry features."""
        if phi.ndim != 3 or any(n < 8 or n % 4 for n in phi.shape):
            raise ValueError("Fine-grid dimensions must be multiples of four, at least eight")
        if not (math.isfinite(inlet) and inlet > 0 and math.isfinite(nu) and nu > 0):
            raise ValueError("Expected positive finite inlet speed and viscosity")
        if not (phi[[0, -1]] > 0).all():
            raise ValueError("The inlet and outlet must be unobstructed")
        h = 4 / phi.size(1)
        # Sample cell centers. Averaging the whole block would artificially
        # erode convex obstacles with radii comparable to the mesh pitch.
        sdf = F.interpolate(
            phi[None, None], scale_factor=0.25, mode="trilinear", align_corners=False
        )[0, 0]
        occupancy, normal, alpha = geometry_features(sdf, h)
        fluid = sdf > 0
        solver = MaskedEllipticSCF3D(fluid, h)
        fine = MaskedEllipticSCF3D(phi > 0, h / 4)
        # Scale distances by coarse mesh pitch and Re by duct height (=1).
        params = sdf.new_tensor((inlet, 1e3 * nu, math.log(inlet / nu) / 8))
        features = torch.cat(
            (
                (sdf / h).tanh()[None],
                occupancy[None],
                normal,
                params[:, None, None, None].expand_as(normal),
            )
        )
        padded = F.pad(occupancy, (0, 1) * 3)
        faces = torch.stack((padded[1:, :-1, :-1], padded[:-1, 1:, :-1], padded[:-1, :-1, 1:]))
        chi = 0.5 * (faces + occupancy)
        drag = (inlet / h) * chi / (1.05 - chi)
        nx, ny, nz = sdf.shape
        sign = sdf.new_ones(3, nx + 2, ny + 2, nz + 2)
        # Tangential reflection at the inlet and side walls. Outlet
        # tangential ghosts use a homogeneous Neumann condition.
        sign[:, 0] = sign[:, :, [0, -1]] = sign[:, :, :, [0, -1]] = -1
        sign[0, 0] = sign[1, :, [0, -1]] = sign[2, :, :, [0, -1]] = 0
        value = torch.zeros_like(sign)
        value[0, 0] = inlet
        fixed = torch.zeros_like(normal, dtype=torch.bool)
        fixed[0, -1] = fixed[1, :, -1] = fixed[2, :, :, -1] = True
        trace = torch.zeros_like(normal)
        trace[0, -1] = inlet
        return Geometry3DContext(
            h,
            inlet,
            nu,
            fluid,
            features,
            drag,
            solver,
            solver.prepare(alpha),
            fine,
            fine.prepare(),
            sign,
            value,
            fixed,
            trace,
        )

    def _condition(self, x: Tensor, context: Geometry3DContext) -> Tensor:
        return torch.cat((x, context.features), dim=0)[None].to(self.encoder[0].weight)

    def _project(self, q: Tensor, context: Geometry3DContext) -> Tensor:
        if not self.constrained:
            return q
        state = context.solver.project(*_unpack(q, context.inlet), plan=context.plan)
        return _upper(state[:3])

    def encode(self, state: XYZ, context: Geometry3DContext) -> Tensor:
        """Restrict MAC fluxes and summarize unresolved velocity variance."""
        if len(state) != 3 or any(
            a.shape != b.shape for a, b in zip(state, context.fine_solver.faces)
        ):
            raise ValueError("Expected fine MAC velocities matching the geometry")
        q = self._project(torch.where(context.fixed, context.trace, _restrict(state)), context)
        centered = cell_velocity(*state)
        variance = F.avg_pool3d(centered.square(), 4) - F.avg_pool3d(centered, 4).square()
        x = torch.cat((q / context.inlet, variance / context.inlet**2))
        memory = self.encoder(self._condition(x, context)).to(q)
        return torch.cat((q[None], memory), dim=1)

    def latent_velocity(self, z: Tensor, context: Geometry3DContext) -> XYZ:
        """Recover all MAC faces without filtering or masking the stored core."""
        if z.shape != (1, self.channels, *context.fluid.shape):
            raise ValueError("Expected one latent tensor matching the geometry")
        return _unpack(z[0, :3], context.inlet)

    def latent_divergence(self, z: Tensor, context: Geometry3DContext) -> Tensor:
        return context.solver.divergence(*self.latent_velocity(z, context))

    def step_latent(self, z: Tensor, dt: float, context: Geometry3DContext) -> Tensor:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a positive finite time step")
        q, memory = z[0, :3], z[0, 3:]
        out = self.closure(self._condition(z[0], context))[0].to(z)
        logits = out[:3]
        # Both maps agree in value and slope at zero. Only one guarantees
        # nonnegative work removed by the shared SGS fluxes.
        gain = 2 * logits.sigmoid() if self.constrained else 1 + 0.5 * logits
        mu = 0.012 * context.inlet * context.spacing * gain
        rate = _sgs_rate(q, mu) / context.spacing**2 + _transport(q, context)
        trial = (q + dt * rate) / (1 + dt * context.drag)
        velocity = self._project(torch.where(context.fixed, context.trace, trial), context)
        blend = -math.expm1(-dt * context.inlet / context.spacing)
        memory = torch.lerp(memory, out[3:].tanh(), blend)
        return torch.cat((velocity, memory))[None]

    def rollout_latent(
        self, z: Tensor, dt: float, steps: int, context: Geometry3DContext
    ) -> Tensor:
        """Advance an uninterrupted trajectory, returning only the terminal latent."""
        if steps < 1:
            raise ValueError("Expected at least one latent step")
        for _ in range(steps):
            z = self.step_latent(z, dt, context)
        return z

    def decode(self, z: Tensor, context: Geometry3DContext) -> XYZ:
        """Both arms receive the same learned lift and sharp physical projection."""
        residual = self.decoder(self._condition(z[0], context))[0].to(z)
        q = z[0, :3] + 0.25 * context.inlet * residual.tanh()
        faces = _prolong(torch.where(context.fixed, context.trace, q), context)
        return context.fine_solver.project(*faces, plan=context.fine_plan)[:3]

    def forward(self, state: XYZ, dt: float, steps: int, context: Geometry3DContext) -> XYZ:
        z = self.encode(state, context)
        return self.decode(self.rollout_latent(z, dt, steps, context), context)


class Unconstrained3DGeomBaseline(PxD3DGeomLatentWorldModel):
    """Matched capacity, continuous drag, signed SGS and no latent projection."""

    constrained = False
