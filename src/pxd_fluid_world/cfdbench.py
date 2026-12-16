"""Lazy, case-wise CFDBench data and deterministic oracle-generated trajectories."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .geometry import (
    MaskedMACGrid,
    condition_vector,
    extract_mac_boundary_flux as extract_mac_boundary_flux,
    mac_to_collocated,
    make_cavity_domain,
    make_cylinder_domain,
    make_dam_domain,
    make_tube_domain,
)
from .oracle_ns2d import NS2DConfig, NS2DOracle

PROBLEMS = ("cavity", "tube", "dam", "cylinder")
SUBSETS = ("bc", "geo", "prop")
Selection: TypeAlias = str | Sequence[str] | None
Sample: TypeAlias = tuple[Tensor, Tensor, Tensor, Tensor, dict[str, str | float]]


def _select(names: Selection, choices: tuple[str, ...]) -> tuple[str, ...]:
    if names is None:
        return choices
    selected = (names,) if isinstance(names, str) else tuple(names)
    if not selected or not set(selected).issubset(choices):
        raise ValueError(f"Expected a nonempty selection from {choices}, got {names!r}")
    return selected


def _parameter(params: dict[str, Any], *keys: str) -> float:
    for key in keys:
        if key in params:
            return float(params[key])
    raise ValueError(f"case.json is missing a required parameter ({', '.join(keys)})")


def _case_grid(
    problem: str, params: dict[str, Any], u: np.ndarray, v: np.ndarray, speed: float
) -> MaskedMACGrid:
    """Map CFDBench geometry to the lower-left-origin (x, y) lattice.

    Use geometry before persistent zeros. The interpolated native cylinder
    records have small nonzero values in the disk, even at its center.
    """
    _, ny, nx = u.shape
    x0, y0 = float(params.get("x_min", 0)), float(params.get("y_min", 0))
    lx = float(params.get("lx", params.get("width", 1 if problem == "cavity" else 2)))
    ly = float(params.get("ly", params.get("height", 1)))
    if "x_max" in params:
        lx = float(params["x_max"]) - x0
    if "y_max" in params:
        ly = float(params["y_max"]) - y0

    mask = None
    if "fluid_mask" in params:
        mask = torch.as_tensor(params["fluid_mask"], dtype=torch.bool).T
    elif problem == "cylinder" and "radius" in params:
        # Native cylinder coordinates place the center at the origin.
        cx = float(params.get("center_x", params.get("cx", 0 if "x_min" in params else lx / 4)))
        cy = float(params.get("center_y", params.get("cy", 0 if "y_min" in params else ly / 2)))
        return make_cylinder_domain(
            nx, ny, lx, ly, cx - x0, cy - y0, float(params["radius"]), speed
        )
    elif problem == "dam" and ("barrier_width" in params or "dam_width" in params):
        left = float(params.get("barrier_left", params.get("dam_pos", 0.5)))
        width = _parameter(params, "barrier_width", "dam_width")
        height = _parameter(params, "barrier_height", "dam_height")
        if not (0 <= left < left + width <= lx and 0 < height < ly):
            raise ValueError("Dam barrier must fit inside the domain")
        # Native dam arrays with dx,dy have stationary samples along the
        # *inclusive* top of the block and x = i*dx. For a 0.05 x 0.1 dam
        # this puts all 15 persistent zeros in columns 22,23 and rows 0..16.
        # Cell-centered coordinates remain the default for custom cases.
        native = "dx" in params and "dy" in params
        offset = 0.0 if native else 0.5
        x = torch.arange(nx, dtype=torch.float64)[:, None] + offset
        y = torch.arange(ny, dtype=torch.float64) + offset
        inside = x >= left * nx / lx - 1e-10
        if native:
            inside &= x <= (left + width) * nx / lx + 1e-10
            below = y <= height * ny / ly + 1e-10
        else:
            inside &= x < (left + width) * nx / lx
            below = y < height * ny / ly
        if not inside.any():  # sub-grid barrier
            inside[(x - (left + width / 2) * nx / lx).abs().argmin()] = True
        mask = ~(inside & below)
    elif problem == "dam" and "step_x" in params:
        return make_dam_domain(
            nx, ny, lx, ly, float(params["step_x"]), float(params["step_h"]), speed
        )
    elif problem in ("cylinder", "dam"):
        # Scan the complete trajectory even if the requested prefix is at rest.
        moving = np.any(u != 0, axis=0) | np.any(v != 0, axis=0)
        if moving.any() and not moving.all():
            mask = torch.from_numpy(moving.T)
        elif problem == "cylinder":
            return make_cylinder_domain(nx, ny, lx, ly, lx / 4, ly / 2, 0.15 * ly, speed)
        else:
            return make_dam_domain(nx, ny, lx, ly, 0.4 * lx, 0.4 * ly, speed)
    return MaskedMACGrid(nx, ny, lx, ly, fluid_mask=mask, name=problem, u_bc=speed)


def estimate_cylinder_velocity(speed: Tensor, axial: Tensor, grid: MaskedMACGrid) -> Tensor:
    """Estimate Cartesian velocities from the interpolated cylinder channels.

    Pass masked speed and axial arrays in (..., x, y) order. The transverse
    sign is missing. Estimate it independently per frame by integrating
    continuity from below after removing the mean defect to respect both
    walls. Smooth the sign near zero to reduce noise from node averaging.
    See scripts/check_cylinder_channels.py for comparison with a raw export.
    """
    if speed.shape != axial.shape or speed.shape[-2:] != (grid.nx, grid.ny):
        raise ValueError("Expected two matching (..., nx, ny) fields")
    transverse_abs = (speed.square() - axial.square()).clamp_min(0).sqrt()
    (dx,) = torch.gradient(axial, dim=-2)
    increment = -(grid.dy / grid.dx) * (dx - dx.mean(-1, keepdim=True))
    estimate = increment.cumsum(-1) - 0.5 * increment
    transverse = transverse_abs * torch.tanh(3 * estimate / (transverse_abs + 1e-4))
    return torch.stack((axial, transverse), -3)


@dataclass(frozen=True)
class CFDBenchCase:
    """One extracted problem/subset/caseXXXX directory."""

    path: Path

    @property
    def parameters(self) -> dict[str, Any]:
        """Native parameters including optional geometry and orientation flags."""
        raw = json.loads((self.path / "case.json").read_text(encoding="utf-8"))
        return {key.lower(): value for key, value in raw.items()}

    def load(self, *, dtype: torch.dtype = torch.float32, frames: int | None = None) -> Sample:
        """Read a masked prefix, converting on-disk (T,y,x) to (T,x,y).

        This preserves channel order. The selected native cylinder files
        contain speed and axial velocity. See estimate_cylinder_velocity.
        """
        problem, subset, case = self.path.parts[-3:]
        params = self.parameters
        speed = _parameter(
            params,
            "vel_top",
            "vel_in",
            "velocity",
            "u_bc",
            "u_lid",
            "u_in",
            "lid_velocity",
            "inlet_velocity",
        )
        rho = _parameter(params, "density", "rho")
        mu = _parameter(params, "viscosity", "mu", "dynamic_viscosity")
        dt = float(params.get("dt", 0.001 if problem == "cylinder" else 0.1))
        # tube/prop/case0050..0059 contain literal zero density. Retain the
        # observations and Re=0, but flag them as unsuitable for time stepping.
        zero_density = problem == "tube" and subset == "prop" and rho == 0
        if (
            (rho <= 0 and not zero_density)
            or min(mu, dt) <= 0
            or not all(map(isfinite, (rho, mu, dt, speed)))
        ):
            raise ValueError(f"Invalid operating conditions in {self.path}")

        u, v = (np.load(self.path / name, mmap_mode="r") for name in ("u.npy", "v.npy"))
        if u.ndim != 3 or u.shape != v.shape or not u.size:
            raise ValueError(f"Expected two matching nonempty (T,y,x) arrays in {self.path}")
        if frames is not None and not 1 <= frames <= len(u):
            raise ValueError(f"Requested {frames} frames but {self.path} contains {len(u)}")

        grid = _case_grid(problem, params, u, v, speed)
        conditions = condition_vector(*torch.tensor((speed, rho, mu), dtype=dtype), grid)
        # Copy only the requested frames from the read-only memory maps.
        x, y = (torch.from_numpy(a[:frames].swapaxes(-2, -1).copy()).to(dtype) for a in (u, v))
        x.masked_fill_(~grid.fluid_mask, 0)
        y.masked_fill_(~grid.fluid_mask, 0)
        # Uniform keys allow mixed-problem DataLoader collation. The rotated
        # flag describes the source, not a request to rotate the arrays again.
        meta = {
            "problem": problem,
            "subset": subset,
            "case": case,
            "dt": dt,
            "boundary": "moving_lid" if problem == "cavity" else "inlet_outlet",
            "rotated": bool(params.get("rotated", False)),
            "valid_conditions": not zero_density,
            "dx": grid.dx,
            "dy": grid.dy,
            "frames": len(u),
        }
        return x, y, conditions, grid.fluid_mask, meta


class CFDBenchDataset(Dataset[Sample]):
    """Return (u, v, conditions, fluid_mask, metadata) per case.

    Use a common frame count and grid size to batch cases with the default
    DataLoader. Without a frame limit each case retains its native length.
    """

    def __init__(
        self,
        root: str | Path,
        problems: Selection = None,
        subsets: Selection = None,
        *,
        dtype: torch.dtype = torch.float32,
        frames: int | None = None,
    ):
        self.dtype, self.frames = dtype, frames
        self.cases = [
            CFDBenchCase(path)
            for problem in _select(problems, PROBLEMS)
            for subset in _select(subsets, SUBSETS)
            for path in sorted((Path(root) / problem / subset).glob("case*"))
            if path.is_dir()
        ]
        if not self.cases:
            raise FileNotFoundError(f"No matching CFDBench cases under {root}")

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, index: int) -> Sample:
        return self.cases[index].load(dtype=self.dtype, frames=self.frames)


class SyntheticCFDBenchDataset(Dataset[Sample]):
    """Generate a deterministic trajectory of steps + 1 frames per index.

    Cases cycle through the requested problems and vary the flow speed,
    density, viscosity, and domain width independently using a local RNG.
    """

    def __init__(
        self,
        num_cases: int = 8,
        *,
        problems: Selection = None,
        nx: int = 16,
        ny: int = 12,
        steps: int = 4,
        dt: float = 0.01,
        seed: int = 0,
        dtype: torch.dtype = torch.float32,
    ):
        if min(num_cases, nx, ny, steps, dt) <= 0:
            raise ValueError("Case count, grid dimensions, steps and dt must be positive")
        self.problems = _select(problems, PROBLEMS)
        self.num_cases, self.nx, self.ny = num_cases, nx, ny
        self.steps, self.dt, self.seed, self.dtype = steps, dt, seed, dtype

    def __len__(self) -> int:
        return self.num_cases

    @torch.no_grad()
    def __getitem__(self, index: int) -> Sample:
        index = range(self.num_cases)[index]
        problem = self.problems[index % len(self.problems)]
        generator = torch.Generator().manual_seed(self.seed + index)
        a, b, c, d = torch.rand(4, generator=generator, dtype=torch.float64).tolist()
        speed, rho, mu = 0.6 + 0.6 * a, 0.9 + 0.3 * b, 0.01 + 0.02 * c
        lx = (1 if problem == "cavity" else 2) * (0.9 + 0.2 * d)
        if problem == "cavity":
            grid = make_cavity_domain(self.nx, self.ny, lx=lx, u_lid=speed)
        else:
            builder = {
                "cylinder": make_cylinder_domain,
                "dam": make_dam_domain,
                "tube": make_tube_domain,
            }
            grid = builder[problem](self.nx, self.ny, lx=lx, u_in=speed)
        cond = condition_vector(*torch.tensor((speed, rho, mu), dtype=self.dtype), grid)
        oracle = NS2DOracle(NS2DConfig(advection_scheme="legacy"))
        initial = oracle.initial_state(cond, grid)
        states = oracle.rollout(initial, cond, grid, self.steps, self.dt)
        fields = torch.cat((mac_to_collocated(initial)[None], mac_to_collocated(states)))
        meta = {
            "problem": problem,
            "subset": "synthetic",
            "case": f"case{index:04d}",
            "dt": self.dt,
        }
        return fields[:, 0], fields[:, 1], cond, grid.fluid_mask, meta
