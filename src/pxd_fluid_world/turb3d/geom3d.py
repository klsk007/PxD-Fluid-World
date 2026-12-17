"""Continuous obstacle fields and sharp-wall finite-volume flow on a cubic MAC mesh.

Lengths are in units of duct height. Spatial indices run (x, y, z) with x
streamwise. Negative distance marks solid. A MAC component has one additional
sample in the direction normal to its face.
"""

from __future__ import annotations

import math
from random import Random

import torch
from torch import Tensor

from .elliptic_scf_3d import MaskedEllipticSCF3D

XYZ = tuple[Tensor, Tensor, Tensor]
SPHERE_RADIUS = 0.14
OOD_GEOMETRIES = ("sphere", "elbow", "torus", "array")


def _norm(*coordinates):
    return sum(x.square() for x in coordinates).sqrt()


def sphere(xyz: XYZ, radius: float) -> Tensor:
    return _norm(*xyz) - radius


def ellipsoid(xyz: XYZ, radii: tuple[float, float, float]) -> Tensor:
    """Euclidean distance via the closest point's scalar Lagrange multiplier.

    The closest point has components a_i^2 x_i / (a_i^2 + lambda). On the
    medial set the shortest-axis denominator can vanish. Assign the remaining
    normalized length to that axis in the limiting solution.
    """
    if min(radii) <= 0:
        raise ValueError("Expected positive ellipsoid radii")
    a2 = tuple(r * r for r in radii)
    terms = tuple((r * x).square() for x, r in zip(xyz, radii))
    hi = sum(terms).sqrt()
    lo = torch.full_like(hi, -min(a2))
    tiny = torch.finfo(hi.dtype).eps * min(a2)

    def constraint(lam):
        return sum(t / (a + lam).clamp_min(tiny).square() for t, a in zip(terms, a2))

    for _ in range(40 if hi.dtype == torch.float64 else 24):
        mid = (lo + hi) * 0.5
        too_close = constraint(mid) > 1
        lo, hi = torch.where(too_close, mid, lo), torch.where(too_close, hi, mid)
    d2 = sum((x * hi / (a + hi).clamp_min(tiny)).square() for x, a in zip(xyz, a2))
    missing = min(a2) * (1 - constraint(hi)).clamp_min(0)
    d = (d2 + torch.where(lo == -min(a2), missing, 0.0)).sqrt()
    return torch.where(hi < 0, -d, d)


def _intersection_distance(*bounds):
    """Distance to an orthant, given signed distances along orthogonal axes."""
    farthest = bounds[0]
    for b in bounds[1:]:
        farthest = torch.maximum(farthest, b)
    return _norm(*(b.clamp_min(0) for b in bounds)) + farthest.clamp_max(0)


def tilted_cylinder(xyz: XYZ, axis, radius: float, half_length: float) -> Tensor:
    length = math.hypot(*axis)
    if len(axis) != 3 or min(radius, half_length, length) <= 0:
        raise ValueError("Expected a nonzero 3D axis and positive cylinder dimensions")
    direction = tuple(a / length for a in axis)
    axial = sum(x * n for x, n in zip(xyz, direction))
    radial = _norm(*(x - n * axial for x, n in zip(xyz, direction)))
    return _intersection_distance(radial - radius, axial.abs() - half_length)


def rounded_box(xyz: XYZ, half_sizes, rounding: float) -> Tensor:
    """A rectangular solid with prescribed outer half-widths and fillet radius."""
    if not 0 <= rounding <= min(half_sizes):
        raise ValueError("Fillet radius must fit in the box")
    bounds = (x.abs() - h + rounding for x, h in zip(xyz, half_sizes))
    return _intersection_distance(*bounds) - rounding


def torus(xyz: XYZ, major=0.20, minor=0.085) -> Tensor:
    """A ring with open bore parallel to the stream."""
    x, y, z = xyz
    return _norm(x, _norm(y, z) - major) - minor


def curved_elbow(xyz: XYZ, bend=0.14, leg=0.17, radius=0.085) -> Tensor:
    """Tube about two tangent segments joined by a circular quarter bend.

    The nearest point is on the arc only in the negative y,z quadrant.
    Outside, the closest of two clamped projections includes both arc ends.
    """
    x, y, z = xyz
    vertical = _norm(y + bend, z - z.clamp(0, leg))
    horizontal = _norm(y - y.clamp(0, leg), z + bend)
    distance = torch.where(
        (y < 0) & (z < 0), _norm(y, z) - bend, torch.minimum(vertical, horizontal)
    )
    return _norm(x, distance) - radius


def _training_field(xyz: XYZ, seed: int) -> Tensor:
    """Four deterministic strata, varying center, dimensions and orientation.

    A sphere occurs only as an overlapping lobe of a connected CSG solid.
    Signed minimum preserves the union interface and exterior distances.
    """
    sample = Random(seed).uniform
    xyz = tuple(x - sample(-0.055, 0.055) for x in xyz)
    kind = seed % 4
    if kind == 0:
        return ellipsoid(xyz, (sample(0.09, 0.14), sample(0.15, 0.21), sample(0.09, 0.17)))
    if kind == 1:
        axis = (sample(-0.7, 0.7), sample(-1, 1), 1.0)
        return tilted_cylinder(xyz, axis, sample(0.08, 0.12), sample(0.12, 0.2))
    box = rounded_box(xyz, tuple(sample(0.09, 0.14) for _ in xyz), sample(0.03, 0.07))
    if kind == 2:
        return box
    x, y, z = xyz
    lobe = sphere((x - 0.055, y - sample(0.12, 0.16), z - sample(-0.06, 0.06)), sample(0.09, 0.12))
    return torch.minimum(box, lobe)


def sdf3d(name: str, shape, *, device="cpu", dtype=torch.float64, seed=0) -> Tensor:
    """Sample the same continuous body independently at each resolution."""
    nx, ny, nz = shape
    if min(shape) < 2 or not dtype.is_floating_point:
        raise ValueError("Expected three grid dimensions >= 2 and floating dtype")
    xyz = torch.meshgrid(
        *(
            (torch.arange(n, device=device, dtype=dtype) + 0.5 - center) / ny
            for n, center in zip(shape, (0.35 * nx, 0.5 * ny, 0.5 * nz))
        ),
        indexing="ij",
    )
    if name == "train":
        return _training_field(xyz, seed)
    if name == "sphere":
        return sphere(xyz, SPHERE_RADIUS)
    if name == "elbow":
        return curved_elbow(xyz)
    if name == "torus":
        return torus(xyz)
    if name == "array":
        x, y, z = xyz
        return torch.minimum(
            sphere((x + 0.05, y + 0.08, z + 0.055), 0.115),
            sphere((x - 0.23, y - 0.08, z - 0.055), 0.105),
        )
    raise ValueError(f"Unknown obstacle {name!r}")


def geometry_features(phi: Tensor, spacing: float, *, alpha_min=0.01) -> XYZ:
    """Continuous solid fraction, outward unit normals and relative permeability.

    Use a cubic smoothstep across a two-cell transition band. The normal
    vanishes at stationary points where its direction is undefined.
    """
    if phi.ndim != 3 or spacing <= 0 or not 0 < alpha_min < 1:
        raise ValueError("Expected 3D distance field, positive spacing, and 0 < alpha_min < 1")
    t = (0.5 - (0.5 / spacing) * phi).clamp(0, 1)
    chi = t.square() * (3 - 2 * t)
    grad = torch.stack(torch.gradient(phi, spacing=spacing))
    normals = torch.nn.functional.normalize(grad, dim=0)
    return chi, normals, alpha_min + (1 - alpha_min) * (1 - chi)


def _pair(q, axis):
    n = q.size(axis) - 1
    return q.narrow(axis, 0, n), q.narrow(axis, 1, n)


def _average(q, axis):
    a, b = _pair(q, axis)
    return 0.5 * (a + b)


def cell_velocity(u: Tensor, v: Tensor, w: Tensor) -> Tensor:
    return torch.stack([_average(q, d) for d, q in enumerate((u, v, w))])


def _inside(q, axis):
    return q.narrow(axis, 1, q.size(axis) - 2)


def _flux(q, axis, speed, nu_h, open_faces=None):
    """One shared advective and viscous flux at each interior dual face."""
    a, b = _pair(q, axis)
    delta = b - a
    dm, dp = _pair(delta, axis)
    # MUSCL half slopes with the minmod limiter. Use donor states on the
    # outermost sample, where only one side of the stencil is available.
    slope = 0.5 * (torch.minimum(dm, dp).clamp_min(0) + torch.maximum(dm, dp).clamp_max(0))
    end = torch.zeros_like(q.narrow(axis, 0, 1))
    left, right = _pair(torch.cat((end, slope, end), axis), axis)
    transport = speed * torch.where(speed >= 0, a + left, b - right)
    flux = transport - nu_h * delta
    if open_faces is not None:
        # At a tangential solid interface the blocked sample is zero.
        # Odd reflection doubles the jump and enforces zero wall velocity.
        flux = torch.where(open_faces, flux, (-2 * nu_h) * delta)
    return flux


class Obstacle3DDNS:
    """Explicit second-order MAC dynamics in a duct with a fixed sharp solid.

    Prescribed plug inflow and equal normal outflow, zero incoming tangential
    momentum, zero-gradient tangential outflow, no-slip on other walls. Start
    with Euler and continue with variable-step Adams–Bashforth and one solve
    per step. Pass each returned tuple directly into the next step to retain
    its history. The caller selects a stable advective and diffusive CFL.
    """

    def __init__(self, phi: Tensor, *, inlet=1.0, nu=0.001, tol=2e-13):
        if phi.ndim != 3 or min(phi.shape) < 3 or not phi.is_floating_point():
            raise ValueError("Expected a floating 3D distance field with >=3 samples per axis")
        if not (math.isfinite(inlet) and inlet > 0 and math.isfinite(nu) and nu >= 0):
            raise ValueError("Expected positive inlet speed and nonnegative viscosity")
        self.phi, self.fluid = phi, phi > 0
        self.inlet, self.nu, self.spacing = inlet, nu, 1 / phi.size(1)
        if not (self.fluid[0] & self.fluid[-1]).all():
            raise ValueError("Uniform inlet and outlet planes must be unobstructed")
        self.solver = MaskedEllipticSCF3D(self.fluid, self.spacing, tol=tol)
        self.plan = self.solver.prepare(torch.ones_like(phi))
        self._open = {}
        for i, mask in enumerate(self.solver.faces):
            for d in range(3):
                if i != d:
                    a, b = _pair(_inside(mask, i), d)
                    self._open[i, d] = a & b
        self._last = self._rate = self.pressure = None

    def initial(self) -> XYZ:
        """Project uniform flow around the obstacle, clearing trajectory history."""
        self._last = self._rate = self.pressure = None
        u, v, w = self.solver.faces
        return self.solver.project(
            u.to(self.phi) * self.inlet,
            torch.zeros_like(v, dtype=self.phi.dtype),
            torch.zeros_like(w, dtype=self.phi.dtype),
            plan=self.plan,
        )[:3]

    def _momentum_rate(self, state, i):
        q = state[i]
        nu_h = self.nu / self.spacing
        # Normal momentum flux lives at pressure centers. The two outer
        # normal faces carry prescribed data and are never time-integrated.
        net = _flux(q, i, _average(q, i), nu_h).diff(dim=i)
        inside = _inside(q, i)
        for d, carrier in enumerate(state):
            if d == i:
                continue
            # Transverse transport lives at edges shared by four MAC cells.
            speed = _average(_inside(carrier, d), i)
            flux = _flux(inside, d, speed, nu_h, self._open[i, d])
            low = (-2 * nu_h) * inside.narrow(d, 0, 1)
            high = (self.inlet if d == 0 else 2 * nu_h) * inside.narrow(d, -1, 1)
            net = net + torch.cat((low, flux, high), d).diff(dim=d)
        boundary = torch.zeros_like(q.narrow(i, 0, 1))
        return torch.cat((boundary, net * (-1 / self.spacing), boundary), i)

    def step(self, state: XYZ, dt: float) -> XYZ:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a positive finite time step")
        rate = tuple(self._momentum_rate(state, i) for i in range(3))
        guess = None
        if self._rate is not None and state is self._last:
            r = 0.5 * dt / self._dt
            trial = tuple(
                q + dt * ((1 + r) * f - r * g) for q, f, g in zip(state, rate, self._rate)
            )
            guess = self.pressure * dt
        else:
            trial = tuple(q + dt * f for q, f in zip(state, rate))
        u, v, w, impulse = self.solver.project(*trial, plan=self.plan, p_init=guess)
        self._last = u, v, w
        self._rate, self._dt = rate, dt
        self.pressure = impulse / dt
        return self._last

    def drag_coefficient(self, radius=SPHERE_RADIUS) -> Tensor:
        """Instantaneous stair-step traction estimate for a sphere at unit density.

        Sum fluid-side pressure on exposed x faces and approximate shear on
        y,z faces using the half-cell no-slip gradient of streamwise velocity.
        """
        if self.pressure is None:
            raise RuntimeError("Advance a step before requesting pressure drag")
        surface = self.fluid
        a, b = _pair(surface, 0)
        pl, pr = _pair(self.pressure, 0)
        force = (pl * (a & ~b) - pr * (b & ~a)).sum()
        ux = _average(self._last[0], 0)
        for d in (1, 2):
            a, b = _pair(surface, d)
            left, right = _pair(ux, d)
            force = force + (2 * self.nu / self.spacing) * ((left + right) * (a ^ b)).sum()
        dynamic = 0.5 * self.inlet**2 * math.pi * radius**2
        return force * self.spacing**2 / dynamic
