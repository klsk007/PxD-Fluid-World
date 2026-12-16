"""Uniform MAC grids. Spatial axes are always (x, y), with y increasing upwards."""

from __future__ import annotations

from copy import copy
from math import isfinite
from typing import TypeAlias

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import pad

MAC: TypeAlias = tuple[Tensor, Tensor]


def _closed_regions(fluid: Tensor, outlet: MAC) -> tuple[Tensor, ...]:
    """Find Neumann components once, including pockets behind immersed barriers."""
    ox, oy = outlet
    anchored = ox[1:] | ox[:-1] | oy[:, 1:] | oy[:, :-1]
    if fluid.all():
        return () if anchored.any() else (fluid,)
    unseen = fluid.cpu().numpy().copy()
    anchors = anchored.cpu().numpy()
    nx, ny = unseen.shape
    closed = []
    for i, j in zip(*np.nonzero(unseen)):
        if not unseen[i, j]:
            continue
        stack = [(i, j)]
        cells = []
        touches_outlet = False
        unseen[i, j] = False
        while stack:
            x, y = stack.pop()
            cells.append((x, y))
            touches_outlet |= anchors[x, y]
            for a, b in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= a < nx and 0 <= b < ny and unseen[a, b]:
                    unseen[a, b] = False
                    stack.append((a, b))
        if not touches_outlet:
            region = torch.zeros_like(fluid)
            xs, ys = zip(*cells)
            region[list(xs), list(ys)] = True
            closed.append(region)
    return tuple(closed)


class MaskedMACGrid:
    """Cell and face topology, independent of floating point precision.

    Supply paired Boolean face masks to override the default boundary layout.
    Faces separating two fluid cells are always interior. Unmarked boundary
    faces are impermeable. The moving lid prescribes a zero normal component,
    with its tangential speed supplied separately to the momentum update.
    """

    def __init__(
        self,
        nx: int,
        ny: int,
        lx: float = 1.0,
        ly: float = 1.0,
        *,
        fluid_mask: Tensor | None = None,
        name: str = "cavity",
        u_bc: float = 1.0,
        dirichlet: MAC | None = None,
        outlet: MAC | None = None,
    ):
        if min(nx, ny) < 1 or not all(isfinite(v) and v > 0 for v in (lx, ly)):
            raise ValueError("Grid sizes and lengths must be positive and finite")
        self.nx, self.ny, self.lx, self.ly = nx, ny, lx, ly
        self.dx, self.dy = lx / nx, ly / ny
        self.name, self.u_bc = name, u_bc
        self.profile: Tensor | None = None
        if fluid_mask is None:
            fluid_mask = torch.ones(nx, ny, dtype=torch.bool)
        fluid = torch.as_tensor(fluid_mask, dtype=torch.bool).clone()
        if fluid.shape != (nx, ny) or not fluid.any():
            raise ValueError("Expected a nonempty (nx, ny) fluid mask")
        self.fluid_mask = fluid
        left, right = pad(fluid, (0, 0, 1, 0)), pad(fluid, (0, 0, 0, 1))
        below, above = pad(fluid, (1, 0)), pad(fluid, (0, 1))
        self.interior = (left & right, below & above)
        boundary = (left ^ right, below ^ above)
        if dirichlet is None:
            dirichlet = self.zeros(dtype=torch.bool)
            if name == "cavity":
                dirichlet[1][:, -1] = fluid[:, -1]
            elif name in ("tube", "dam", "cylinder"):
                dirichlet[0][0] = fluid[0]
        if outlet is None:
            outlet = self.zeros(dtype=torch.bool)
            if name in ("tube", "dam", "cylinder"):
                outlet[0][-1] = fluid[-1]
        self.dirichlet = self._mask_pair(dirichlet)
        self.outlet = self._mask_pair(outlet)
        for d, o, b in zip(self.dirichlet, self.outlet, boundary):
            if ((d & o) | ((d | o) & ~b)).any():
                raise ValueError("Prescribed and outlet faces must be disjoint boundary faces")
        self.active = (self.interior[0] | self.outlet[0], self.interior[1] | self.outlet[1])
        self.solid = (~(self.active[0] | self.dirichlet[0]), ~(self.active[1] | self.dirichlet[1]))
        self.closed_regions = _closed_regions(fluid, self.outlet)

    @property
    def device(self) -> torch.device:
        return self.fluid_mask.device

    def _mask_pair(self, masks: MAC) -> MAC:
        if len(masks) != 2 or any(x.shape != y.shape for x, y in zip(masks, self.interior)):
            raise ValueError("Expected paired MAC face masks")
        return (
            masks[0].to(self.device, torch.bool).clone(),
            masks[1].to(self.device, torch.bool).clone(),
        )

    def to(self, device: torch.device | str) -> MaskedMACGrid:
        """Return an equivalent grid with masks on the requested device."""
        if self.device == torch.device(device):
            return self
        grid = copy(self)
        grid.fluid_mask = self.fluid_mask.to(device)
        if self.profile is not None:
            grid.profile = self.profile.to(device)
        for name in ("interior", "dirichlet", "outlet", "active", "solid", "closed_regions"):
            setattr(grid, name, tuple(m.to(device) for m in getattr(self, name)))
        return grid

    def with_profile(self, profile: Tensor) -> MaskedMACGrid:
        """Scale the nominal speed at each inlet or lid cell, preserving gradients."""
        length = self.nx if self.name == "cavity" else self.ny
        if profile.shape != (length,) or not profile.isfinite().all():
            raise ValueError(f"Expected a finite boundary profile of length {length}")
        grid = copy(self)
        grid.profile = profile.to(self.device)
        return grid

    def drive_profile(self, speed: Tensor) -> Tensor:
        """Return the driven speed broadcastable over cells, including the lid."""
        value = speed[..., None, None]
        if self.profile is None:
            return value
        shape = self.profile.to(speed)
        return value * (shape[:, None] if self.name == "cavity" else shape)

    def zeros(
        self,
        *batch_shape: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> MAC:
        return (
            torch.zeros(
                *batch_shape, self.nx + 1, self.ny, dtype=dtype, device=device or self.device
            ),
            torch.zeros(
                *batch_shape, self.nx, self.ny + 1, dtype=dtype, device=device or self.device
            ),
        )

    def boundary_flux(self, u_bc: Tensor | float | None = None) -> MAC:
        """Return prescribed normal components in positive Cartesian directions."""
        speed = torch.as_tensor(self.u_bc if u_bc is None else u_bc, device=self.device)
        normal = self.drive_profile(speed) if self.name != "cavity" else speed[..., None, None]
        return normal * self.dirichlet[0], torch.zeros_like(
            speed[..., None, None]
        ) * self.dirichlet[1]

    def enforce_bc(self, velocity: MAC, bc_flux: MAC | None = None) -> MAC:
        if bc_flux is None:
            bc_flux = self.boundary_flux(
                torch.as_tensor(self.u_bc, dtype=velocity[0].dtype, device=self.device)
            )
        x, y = velocity
        bx, by = bc_flux
        return (
            torch.where(self.dirichlet[0], bx, x.masked_fill(self.solid[0], 0)),
            torch.where(self.dirichlet[1], by, y.masked_fill(self.solid[1], 0)),
        )

    def divergence(self, velocity: MAC) -> Tensor:
        x, y = velocity
        # Measure cancellation of opposing fluxes without rounding each derivative first.
        if x.dtype == torch.float32:
            return self.divergence((x.double(), y.double())).float()
        return (x.diff(dim=-2) / self.dx + y.diff(dim=-1) / self.dy).masked_fill(
            ~self.fluid_mask, 0
        )

    def gradient(self, pressure: Tensor) -> MAC:
        """Cell pressure gradient with half-cell distances to p=0 outlets."""
        p = pressure.masked_fill(~self.fluid_mask, 0)
        return (
            pad(p, (0, 0, 1, 1)).diff(dim=-2) * (self.interior[0] + 2 * self.outlet[0]) / self.dx,
            pad(p, (1, 1)).diff(dim=-1) * (self.interior[1] + 2 * self.outlet[1]) / self.dy,
        )


DomainMask = MaskedMACGrid


def make_cavity_domain(
    nx: int, ny: int, lx: float = 1.0, ly: float = 1.0, u_lid: float = 1.0
) -> MaskedMACGrid:
    return MaskedMACGrid(nx, ny, lx, ly, name="cavity", u_bc=u_lid)


def make_tube_domain(
    nx: int, ny: int, lx: float = 2.0, ly: float = 1.0, u_in: float = 1.0
) -> MaskedMACGrid:
    return MaskedMACGrid(nx, ny, lx, ly, name="tube", u_bc=u_in)


def _centers(n: int, length: float) -> Tensor:
    return (torch.arange(n, dtype=torch.float64) + 0.5) * (length / n)


def make_cylinder_domain(
    nx: int,
    ny: int,
    lx: float = 2.0,
    ly: float = 1.0,
    cx: float = 0.5,
    cy: float = 0.5,
    radius: float = 0.15,
    u_in: float = 1.0,
) -> MaskedMACGrid:
    if radius <= 0:
        raise ValueError("Cylinder radius must be positive")
    x, y = _centers(nx, lx)[:, None], _centers(ny, ly)
    fluid = (x - cx).square() + (y - cy).square() > radius**2
    return MaskedMACGrid(nx, ny, lx, ly, fluid_mask=fluid, name="cylinder", u_bc=u_in)


def make_dam_domain(
    nx: int,
    ny: int,
    lx: float = 2.0,
    ly: float = 1.0,
    step_x: float = 0.8,
    step_h: float = 0.4,
    u_in: float = 1.0,
) -> MaskedMACGrid:
    x, y = _centers(nx, lx)[:, None], _centers(ny, ly)
    fluid = (x >= step_x) | (y >= step_h)
    return MaskedMACGrid(nx, ny, lx, ly, fluid_mask=fluid, name="dam", u_bc=u_in)


def collocated_to_mac(field: Tensor) -> MAC:
    """Linear interpolation from (..., 2, nx, ny), extending edge values."""
    x, y = field.unbind(dim=-3)
    return (
        torch.cat((x[..., :1, :], (x[..., :-1, :] + x[..., 1:, :]) / 2, x[..., -1:, :]), dim=-2),
        torch.cat((y[..., :1], (y[..., :-1] + y[..., 1:]) / 2, y[..., -1:]), dim=-1),
    )


def mac_to_collocated(velocity: MAC) -> Tensor:
    x, y = velocity
    return torch.stack(
        ((x[..., :-1, :] + x[..., 1:, :]) / 2, (y[..., :-1] + y[..., 1:]) / 2), dim=-3
    )


def balance_mac_boundary_flux(flux: MAC, grid: MaskedMACGrid) -> MAC:
    """Retain the boundary trace and remove its net outward volume flux.

    Closed components, including cavity lids and isolated inlet pockets,
    have no imposed normal flow. Add a uniform outward speed correction
    over open outlet faces, preserving the measured profile variations.
    This initializes pressure outlets without prescribing them in the SCF.
    """
    x, y = flux
    if grid.name == "cavity":
        return torch.zeros_like(x), torch.zeros_like(y)
    connected = grid.fluid_mask
    for region in grid.closed_regions:
        connected = connected & ~region
    # Signed outward face incidence. Interior and solid faces vanish.
    cells = connected.to(x)
    sx = -pad(cells, (0, 0, 1, 1)).diff(dim=-2)
    sy = -pad(cells, (1, 1)).diff(dim=-1)
    x = x * (grid.dirichlet[0] | grid.outlet[0]) * sx.abs()
    y = y * (grid.dirichlet[1] | grid.outlet[1]) * sy.abs()
    net = (x * sx).sum((-2, -1), keepdim=True) * grid.dy
    net = net + (y * sy).sum((-2, -1), keepdim=True) * grid.dx
    ox, oy = grid.outlet
    length = ox.sum().to(x) * grid.dy + oy.sum().to(x) * grid.dx
    correction = net / length.clamp_min(min(grid.dx, grid.dy))
    return x - correction * sx * ox, y - correction * sy * oy


def extract_mac_boundary_flux(u_collocated: Tensor, grid: MaskedMACGrid) -> MAC:
    """Return mass-compatible MAC normal traces from (..., 2, nx, ny) cells."""
    if u_collocated.shape[-3:] != (2, grid.nx, grid.ny):
        raise ValueError("Expected (..., 2, nx, ny) collocated velocities")
    return balance_mac_boundary_flux(collocated_to_mac(u_collocated), grid)


def condition_vector(
    u_bc: Tensor | float, rho: Tensor | float, mu: Tensor | float, grid: MaskedMACGrid
) -> Tensor:
    """Construct differentiable [speed, density, viscosity, Re, Lx, Ly] conditions."""
    dtype = torch.get_default_dtype()
    for value in (u_bc, rho, mu):
        if isinstance(value, Tensor):
            dtype = torch.promote_types(dtype, value.dtype)
    values = [torch.as_tensor(v, device=grid.device, dtype=dtype) for v in (u_bc, rho, mu)]
    speed, density, viscosity = torch.broadcast_tensors(*values)
    lengths = torch.ones_like(speed)
    re = speed.abs() * density * grid.ly / viscosity
    return torch.stack(
        (speed, density, viscosity, re, lengths * grid.lx, lengths * grid.ly), dim=-1
    )
