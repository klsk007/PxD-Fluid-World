"""Conditioned residual dynamics on a coarse grid with a MAC velocity skip path."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .elliptic_scf import MaskedEllipticSCF
from .geometry import MAC, MaskedMACGrid, collocated_to_mac, mac_to_collocated


def _boundary_cells(faces: MAC) -> Tensor:
    """Cell support of the prescribed or outlet boundary faces."""
    x, y = faces
    return x[:-1] | x[1:] | y[:, :-1] | y[:, 1:]


class ConditionEncoder(nn.Module):
    """Map (..., 6) operating conditions and domain statistics to FiLM scale and shift."""

    def __init__(self, latent_channels: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(9, 2 * latent_channels),
            nn.SiLU(),
            nn.Linear(2 * latent_channels, 2 * latent_channels),
        )

    def forward(self, cond: Tensor, grid: MaskedMACGrid) -> tuple[Tensor, Tensor]:
        speed, rho, mu, re, lx, ly = cond.unbind(-1)
        stats = (
            torch.stack(
                [grid.fluid_mask, _boundary_cells(grid.dirichlet), _boundary_cells(grid.outlet)]
            )
            .to(cond)
            .mean((-2, -1))
        )
        features = torch.stack((speed, rho.log(), mu.log(), re.abs().log1p(), lx, ly), -1)
        film = self.mlp(torch.cat((features, stats.expand(*cond.shape[:-1], 3)), dim=-1))
        scale, shift = film.chunk(2, dim=-1)
        return 1 + scale[..., None, None], shift[..., None, None]


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.layers(x)


class MaskedLatentAutoencoder(nn.Module):
    """Encode cell velocities with masks, then restore exact face data on reconstruction.

    `encode` and `decode` operate on (..., channels, nx, ny) cell fields.
    `forward` takes a cell field and returns the reconstructed pair of MAC tensors.
    """

    def __init__(self, latent_channels: int = 16, stride: int = 2):
        super().__init__()
        if stride < 1 or latent_channels < 1:
            raise ValueError("stride and latent_channels must be positive")
        self.stride = stride
        self.encoder = nn.Sequential(
            nn.Conv2d(6, latent_channels, 3, padding=1), _ResidualBlock(latent_channels)
        )
        self.decoder = nn.Sequential(
            _ResidualBlock(latent_channels), nn.SiLU(), nn.Conv2d(latent_channels, 2, 3, padding=1)
        )

    def encode(
        self, field: Tensor, grid: MaskedMACGrid, u_bc: Tensor | float | None = None
    ) -> Tensor:
        if min(grid.nx, grid.ny) < self.stride:
            raise ValueError("the grid must be at least as large as the encoder stride")
        batch = field.shape[:-3]
        speed = torch.as_tensor(
            grid.u_bc if u_bc is None else u_bc, dtype=field.dtype, device=field.device
        )
        driven = _boundary_cells(grid.dirichlet)
        geometry = torch.stack((grid.fluid_mask, driven, _boundary_cells(grid.outlet)))
        profile = grid.drive_profile(speed.expand(batch)).unsqueeze(-3) * driven
        inputs = torch.cat(
            (field * grid.fluid_mask, geometry.expand(*batch, -1, -1, -1), profile), -3
        )
        encoded = self.encoder(inputs.reshape(-1, 6, grid.nx, grid.ny))
        # Adaptive pooling keeps the far boundary in odd-sized grids.
        z = F.adaptive_avg_pool2d(encoded, (grid.nx // self.stride, grid.ny // self.stride))
        return z.reshape(*batch, *z.shape[-3:])

    def decode(self, z: Tensor, grid: MaskedMACGrid) -> Tensor:
        up = F.interpolate(
            z.reshape(-1, *z.shape[-3:]),
            size=(grid.nx, grid.ny),
            mode="bilinear",
            align_corners=False,
        )
        decoded = self.decoder(up).reshape(*z.shape[:-3], 2, grid.nx, grid.ny)
        return decoded * grid.fluid_mask

    def forward(
        self, field: Tensor, grid: MaskedMACGrid, u_bc: Tensor | float | None = None
    ) -> MAC:
        cells = self.decode(self.encode(field, grid, u_bc), grid)
        speed = torch.as_tensor(
            grid.u_bc if u_bc is None else u_bc, device=field.device, dtype=field.dtype
        )
        return grid.enforce_bc(collocated_to_mac(cells), grid.boundary_flux(speed))


class PxDFluidWorldModel(nn.Module):
    """FiLM-conditioned latent update and a projected residual in MAC space.

    Conditions are (..., 6) in the order (u_bc, rho, mu, Re, lx, ly). The state
    and conditions may have broadcastable batch dimensions on a shared grid.
    """

    _project = True

    def __init__(self, latent_channels: int = 16, stride: int = 2):
        super().__init__()
        self.condition_encoder = ConditionEncoder(latent_channels)
        self.autoencoder = MaskedLatentAutoencoder(latent_channels, stride)
        self.dynamics = _ResidualBlock(latent_channels)

    def step(
        self,
        u_mac: MAC,
        cond: Tensor,
        grid: MaskedMACGrid,
        dt: float,
        *,
        return_pressure: bool = False,
    ) -> MAC | tuple[MAC, Tensor]:
        """Advance one time step, optionally returning pressure in physical units."""
        if dt <= 0 or not math.isfinite(dt):
            raise ValueError("dt must be finite and positive")
        if cond.shape[-1] != 6 or (cond[..., 1:3] <= 0).any():
            raise ValueError("expected six condition values with positive rho and mu")
        if return_pressure and not self._project:
            raise ValueError("the unconstrained baseline has no pressure solve")

        grid = grid.to(u_mac[0].device)
        batch = torch.broadcast_shapes(u_mac[0].shape[:-2], cond.shape[:-1])
        cond = cond.to(u_mac[0]).expand(*batch, 6)
        speed = cond[..., 0]
        flux = grid.boundary_flux(speed)
        u, v = grid.enforce_bc(u_mac, flux)
        cells = mac_to_collocated((u, v))
        z = self.autoencoder.encode(cells, grid, speed)
        scale, shift = self.condition_encoder(cond, grid)
        h = scale * z + shift
        dz = self.dynamics(h.reshape(-1, *h.shape[-3:])).reshape_as(h)
        acceleration = self.autoencoder.decode(h + dt * dz, grid)
        ax, ay = collocated_to_mac(acceleration)
        # Retain sub-cell face information across steps, including at dt -> 0.
        tentative = u + dt * ax, v + dt * ay
        if not self._project:
            return grid.enforce_bc(tentative, flux)
        alpha = cond[..., 1, None, None].reciprocal()
        state, impulse = MaskedEllipticSCF(grid).project(tentative, flux, alpha)
        return (state, impulse / dt) if return_pressure else state

    def forward(self, u_mac: MAC, cond: Tensor, grid: MaskedMACGrid, dt: float) -> MAC:
        return self.step(u_mac, cond, grid, dt)

    def rollout(
        self,
        u0_mac: MAC,
        cond: Tensor,
        grid: MaskedMACGrid,
        steps: int,
        dt: float,
        *,
        return_pressure: bool = False,
    ) -> MAC | tuple[MAC, Tensor]:
        """Stack post-step faces (and optionally pressures) along dimension -3."""
        if steps < 1:
            raise ValueError("rollout needs at least one step")
        state = u0_mac
        states, pressures = [], []
        for _ in range(steps):
            if return_pressure:
                state, pressure = self.step(state, cond, grid, dt, return_pressure=True)
                pressures.append(pressure)
            else:
                state = self.step(state, cond, grid, dt)
            states.append(state)
        u, v = zip(*states)
        trajectory = torch.stack(u, -3), torch.stack(v, -3)
        return (trajectory, torch.stack(pressures, -3)) if return_pressure else trajectory


class UnconstrainedFluidBaseline(PxDFluidWorldModel):
    """Identical network and face boundary conditions, with pressure projection disabled."""

    _project = False
