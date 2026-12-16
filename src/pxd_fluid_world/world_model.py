"""Conditioned residual dynamics on a coarse grid with a MAC velocity skip path."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import elliptic_scf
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


class _FourierBlock(nn.Module):
    """Mix channels at the positive and negative low x frequencies of an rFFT."""

    def __init__(self, channels: int, modes: int):
        super().__init__()
        # Store real and imaginary parts together so .double() also promotes the FFT kernel.
        self.weights = nn.Parameter(
            torch.randn(2, modes, modes, channels, channels, 2) / math.sqrt(2 * channels)
        )
        self.pointwise = nn.Conv2d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        nx, ny = x.shape[-2:]
        modes = self.weights.shape[1]
        mx, my = min(modes, nx // 2), min(modes, ny // 2 + 1)
        spectrum = torch.fft.rfft2(x, norm="ortho")
        mixed = torch.zeros_like(spectrum)
        for sign, band in enumerate((slice(0, mx), slice(nx - mx, nx))):
            kernel = torch.view_as_complex(self.weights[sign, :mx, :my])
            mixed[..., band, :my] = torch.einsum(
                "bixy,xyio->boxy", spectrum[..., band, :my], kernel
            )
        return self.pointwise(x) + torch.fft.irfft2(mixed, (nx, ny), norm="ortho")


class _ConditionedOperator(nn.Module):
    """Two-scale reduction with skip connections, or two full-resolution FNO layers."""

    def __init__(self, channels: int, modes: int, fno: bool):
        super().__init__()
        if min(channels, modes) < 1:
            raise ValueError("channels and modes must be positive")
        self.fno = fno
        self.film = ConditionEncoder(channels)
        if fno:
            self.lift = nn.Conv2d(8, channels, 1)
            self.layers = nn.ModuleList(_FourierBlock(channels, modes) for _ in range(2))
            self.decode = nn.Conv2d(channels, channels, 1)
        else:
            self.lift = nn.Conv2d(8, channels, 3, padding=1)
            self.down = nn.ModuleList(
                nn.Conv2d(channels, channels, 3, stride=2, padding=1) for _ in range(2)
            )
            self.mix = _FourierBlock(channels, modes)
            self.up = nn.ModuleList(
                nn.Conv2d(2 * channels, channels, 3, padding=1) for _ in range(2)
            )
            self.decode = nn.Conv2d(channels, channels, 3, padding=1)
        self.head = nn.Conv2d(channels, 2 if fno else 3, 1)
        # Begin close to the identity before learning residuals over a snapshot interval.
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, inputs: Tensor, cond: Tensor, grid: MaskedMACGrid) -> Tensor:
        dtype = self.lift.weight.dtype
        scale, shift = self.film(cond.to(dtype).reshape(-1, 6), grid)
        scale = 1 + 0.5 * torch.tanh(scale - 1)
        shift = 0.5 * torch.tanh(shift)

        def activate(z: Tensor) -> Tensor:
            return F.silu(z * scale + shift)

        h = activate(self.lift(inputs.to(dtype).reshape(-1, 8, grid.nx, grid.ny)))
        if self.fno:
            for layer in self.layers:
                h = activate(layer(h))
        else:
            skips = []
            for down in self.down:
                skips.append(h)
                h = activate(down(h))
            h = h + activate(self.mix(h))
            for up, skip in zip(self.up, reversed(skips)):
                h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                h = activate(up(torch.cat((h, skip), dim=1)))
        output = self.head(F.silu(self.decode(h))).to(inputs)
        return output.reshape(*cond.shape[:-1], -1, grid.nx, grid.ny)


def _transport_rate(
    faces: MAC, cells: Tensor, nu: Tensor, speed: Tensor, grid: MaskedMACGrid
) -> Tensor:
    """Skew advection and dissipative variable-viscosity diffusion on fluid cells.

    Across an interior face i -> j with normal speed a, advection contributes
    -a q_j/(2h) to i and +a q_i/(2h) to j. The pair does zero net work even
    for non-solenoidal inputs. Symmetric viscosity contributes opposite fluxes
    proportional to q_j - q_i. Open ports and a moving lid can supply energy.
    """
    rate = torch.zeros_like(cells)
    for axis, h, normal, inside, fixed, out in zip(
        (-2, -1), (grid.dx, grid.dy), faces, grid.interior, grid.dirichlet, grid.outlet
    ):
        n = normal.shape[axis]
        padding = (0, 0, 1, 1) if axis == -2 else (1, 1)
        qp = F.pad(cells, padding)
        k = F.pad(nu, padding)
        # A prescribed face is half a cell from its sole fluid neighbor.
        k = (k.narrow(axis, 0, n) + k.narrow(axis, 1, n)) * torch.where(inside, 0.5, 2.0) / h**2
        k = k.unsqueeze(-3)
        a = normal.unsqueeze(-3) / (2 * h)
        left, right = qp.narrow(axis, 0, n), qp.narrow(axis, 1, n)
        # The missing neighbor is stationary by default, with zero gradient on outlets.
        edge = (left + right) * out
        if axis == -2:
            driven = normal * fixed
        elif grid.name == "cavity":
            driven = grid.drive_profile(speed) * fixed
        else:
            driven = None
        if driven is not None:
            edge = edge + torch.stack((driven, torch.zeros_like(driven)), dim=-3)
        minus, plus = (k + a) * (left + edge), (k - a) * (right + edge)
        rate = rate + minus.narrow(axis, 0, n - 1) + plus.narrow(axis, 1, n - 1)
        rate = rate - (k.narrow(axis, 0, n - 1) + k.narrow(axis, 1, n - 1)) * cells
    return rate * grid.fluid_mask


class PxDFluidWorldModelV2(nn.Module):
    """FiLM U-Net, spectral bottleneck, skew transport and XL-SCF projection.

    The neural residual spans the snapshot interval. A CFL-limited explicit
    transport increment supplies a local physics prior for sparse snapshots.
    Network weights may stay in float32 when the MAC state is float64.
    """

    _project = True
    _fno = False

    def __init__(self, channels: int = 32, modes: int = 4):
        super().__init__()
        self.operator = _ConditionedOperator(channels, modes, self._fno)

    @staticmethod
    def sgs_viscosity(logits: Tensor, speed_scale: Tensor, grid: MaskedMACGrid) -> Tensor:
        """Bound the eddy viscosity by a multiple of the cell mixing length times speed."""
        return 0.2 * min(grid.dx, grid.dy) * speed_scale * torch.sigmoid(logits - 2)

    def step(
        self,
        u_mac: MAC,
        cond: Tensor,
        grid: MaskedMACGrid,
        dt: float,
        *,
        return_pressure: bool = False,
        xl_state: elliptic_scf.XLSCFState | None = None,
    ) -> MAC | tuple[MAC, Tensor]:
        """Advance one frame, optionally warming the impulse solve from a trajectory state."""
        if dt <= 0 or not math.isfinite(dt):
            raise ValueError("dt must be finite and positive")
        if cond.shape[-1] != 6 or not cond.isfinite().all() or (cond[..., 1:3] <= 0).any():
            raise ValueError("expected six finite condition values with positive rho and mu")
        if return_pressure and not self._project:
            raise ValueError("the unconstrained baseline has no pressure solve")
        grid = grid.to(u_mac[0].device)
        nx, ny = grid.nx, grid.ny
        batch = torch.broadcast_shapes(u_mac[0].shape[:-2], cond.shape[:-1])
        cond = cond.to(u_mac[0]).expand(*batch, 6)
        speed, rho, mu = cond[..., :3].unbind(-1)
        flux = grid.boundary_flux(speed)
        faces = grid.enforce_bc(u_mac, flux)
        cells = mac_to_collocated(faces) * grid.fluid_mask
        scale = speed.abs().clamp_min(1e-3)[..., None, None]
        x = torch.linspace(-1, 1, nx, device=cells.device, dtype=cells.dtype)
        y = torch.linspace(-1, 1, ny, device=cells.device, dtype=cells.dtype)
        driven = _boundary_cells(grid.dirichlet)
        geometry = torch.stack(
            (
                grid.fluid_mask,
                driven,
                _boundary_cells(grid.outlet),
                *torch.meshgrid(x, y, indexing="ij"),
            )
        )
        profile = grid.drive_profile(speed) * driven / scale
        inputs = torch.cat(
            (
                cells / scale.unsqueeze(-3),
                geometry.expand(*batch, 5, nx, ny),
                profile.unsqueeze(-3),
            ),
            dim=-3,
        )
        pred = self.operator(inputs, cond, grid)
        gain = scale * (dt * scale / grid.ly).clamp_max(0.3)
        delta = gain.unsqueeze(-3) * torch.tanh(pred[..., :2, :, :]) * grid.fluid_mask
        if not self._fno:
            nu = (mu / rho)[..., None, None] + self.sgs_viscosity(pred[..., 2, :, :], scale, grid)
            nu = nu * grid.fluid_mask
            rate = _transport_rate(faces, cells, nu, speed, grid)
            cfl = (
                faces[0].abs().amax((-2, -1), True) / grid.dx
                + faces[1].abs().amax((-2, -1), True) / grid.dy
                + 2 * nu.amax((-2, -1), True) * (grid.dx**-2 + grid.dy**-2)
            )
            delta = delta + rate * (0.3 / cfl).clamp_max(dt).unsqueeze(-3)
        du, dv = collocated_to_mac(delta)
        tentative = faces[0] + du, faces[1] + dv
        if not self._project:
            return grid.enforce_bc(tentative, flux)
        solver = MaskedEllipticSCF(grid, preconditioner="multigrid")
        p_init = xl_state.step_predict() if xl_state is not None else None
        state, p = solver.project(tentative, flux, rho.reciprocal()[..., None, None], p_init=p_init)
        if xl_state is not None:
            xl_state.update(p)
        return (state, p / dt) if return_pressure else state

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
        """Return post-step faces on axis -3, with XL history local to this rollout."""
        if steps < 1:
            raise ValueError("rollout needs at least one step")
        history = elliptic_scf.XLSCFState() if self._project else None
        states, pressures = [], []
        state = u0_mac
        for _ in range(steps):
            result = self.step(
                state, cond, grid, dt, return_pressure=return_pressure, xl_state=history
            )
            if return_pressure:
                state, pressure = result
                pressures.append(pressure)
            else:
                state = result
            states.append(state)
        u, v = zip(*states)
        trajectory = torch.stack(u, -3), torch.stack(v, -3)
        return (trajectory, torch.stack(pressures, -3)) if return_pressure else trajectory


class UnconstrainedFluidBaselineV2(PxDFluidWorldModelV2):
    """Matched U-Net, transport and boundary lift with the pressure solve disabled."""

    _project = False


class FNO2dFluidBaseline(PxDFluidWorldModelV2):
    """FiLM FNO with a MAC residual and prescribed boundary lift, without projection."""

    _project = False
    _fno = True
