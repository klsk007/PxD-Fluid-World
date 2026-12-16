"""Conditioned residual dynamics on a coarse grid with a MAC velocity skip path."""

from __future__ import annotations

import math
from weakref import WeakKeyDictionary

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import elliptic_scf, oracle_ns2d
from .elliptic_scf import MaskedEllipticSCF
from .geometry import (
    MAC,
    MaskedMACGrid,
    balance_mac_boundary_flux,
    collocated_to_mac,
    extract_mac_boundary_flux,
    mac_to_collocated,
)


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

    def __init__(
        self, channels: int, modes: int, fno: bool, input_channels: int = 8, outputs: int = 3
    ):
        super().__init__()
        if min(channels, modes) < 1:
            raise ValueError("channels and modes must be positive")
        self.fno = fno
        self.film = ConditionEncoder(channels)
        if fno:
            self.lift = nn.Conv2d(input_channels, channels, 1)
            self.layers = nn.ModuleList(_FourierBlock(channels, modes) for _ in range(2))
            self.decode = nn.Conv2d(channels, channels, 1)
        else:
            self.lift = nn.Conv2d(input_channels, channels, 3, padding=1)
            self.down = nn.ModuleList(
                nn.Conv2d(channels, channels, 3, stride=2, padding=1) for _ in range(2)
            )
            self.mix = _FourierBlock(channels, modes)
            self.up = nn.ModuleList(
                nn.Conv2d(2 * channels, channels, 3, padding=1) for _ in range(2)
            )
            self.decode = nn.Conv2d(channels, channels, 3, padding=1)
        self.head = nn.Conv2d(channels, 2 if fno else outputs, 1)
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

        features = inputs.to(dtype).reshape(-1, self.lift.in_channels, grid.nx, grid.ny)
        h = activate(self.lift(features))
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
    faces: MAC,
    cells: Tensor,
    nu: Tensor,
    speed: Tensor,
    grid: MaskedMACGrid,
    *,
    lid_profile: Tensor | None = None,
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
            lid = grid.drive_profile(speed) if lid_profile is None else lid_profile
            driven = lid * fixed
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

    def _rollout_context(self, u0_mac: MAC, grid: MaskedMACGrid) -> dict[str, Tensor]:
        return {}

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
        return self._rollout(
            u0_mac, cond, grid, steps, dt, return_pressure, **self._rollout_context(u0_mac, grid)
        )

    def _rollout(
        self,
        u0_mac: MAC,
        cond: Tensor,
        grid: MaskedMACGrid,
        steps: int,
        dt: float,
        return_pressure: bool,
        history: elliptic_scf.XLSCFState | None = None,
        **context: Tensor,
    ) -> MAC | tuple[MAC, Tensor]:
        if steps < 1:
            raise ValueError("rollout needs at least one step")
        if history is None and self._project:
            history = elliptic_scf.XLSCFState()
        states, pressures = [], []
        state = u0_mac
        for _ in range(steps):
            result = self.step(
                state, cond, grid, dt, return_pressure=return_pressure, xl_state=history, **context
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


def _driven_trace(cells: Tensor, grid: MaskedMACGrid) -> Tensor:
    """The lid is tangential and therefore absent from the normal MAC flux."""
    if grid.name == "cavity":
        return cells[..., 0, :, -1]
    return cells[..., 0, 0, :]


class FluxCalibratedBC(nn.Module):
    """Calibrate a trace from a snapshot and six nominal conditions.

    The inlet of a transient can be much faster than the downstream field.
    In a solenoidal channel every cross section carries the same flux. Start
    from its spatial average and advance at a learned multiple of U² dt / Lx,
    with a smooth limiter at the target. The measured cross-stream variations
    still enter the profile. The outlet correction changes its mean only.
    In a cavity the measured lid is tangential and all normal fluxes vanish.
    """

    def __init__(self, use_observed_bc_trace: bool = True):
        super().__init__()
        self.use_observed_bc_trace = use_observed_bc_trace
        self.condition_encoder = ConditionEncoder(8)
        self.gates = nn.Sequential(nn.Linear(21, 24), nn.SiLU(), nn.Linear(24, 4))
        nn.init.zeros_(self.gates[-1].bias)
        nn.init.normal_(self.gates[-1].weight, std=0.01)

    def calibrate(
        self,
        cells: Tensor,
        cond: Tensor,
        grid: MaskedMACGrid,
        dt: float,
        initial_trace: Tensor | None = None,
    ) -> tuple[MAC, Tensor, Tensor, Tensor]:
        """Return balanced normal faces plus predicted, initial and current traces."""
        batch = torch.broadcast_shapes(cells.shape[:-3], cond.shape[:-1])
        cells = cells.expand(*batch, -1, -1, -1)
        cond = cond.to(cells).expand(*batch, 6)
        speed = cond[..., :1]
        cavity = grid.name == "cavity"
        port = grid.dirichlet[1][:, -1] if cavity else grid.dirichlet[0][0]
        nominal = grid.drive_profile(cond[..., 0]).reshape(*batch, -1) * port
        measured = extract_mac_boundary_flux(cells, grid)
        if not self.use_observed_bc_trace:
            prescribed = nominal
            first = current = nominal
        else:
            current = _driven_trace(cells, grid) if cavity else measured[0][..., 0, :]
            current = current.expand_as(nominal) * port
            first = current if initial_trace is None else initial_trace.expand_as(nominal) * port
            count = port.sum().clamp_min(1)
            bulk = (cells[..., 0, :, :] * grid.fluid_mask).sum((-2, -1)) / (grid.nx * count)
            bulk = bulk[..., None].expand_as(speed)
            scale = speed.abs().clamp_min(1e-5)
            dtype = self.gates[0].weight.dtype
            film = self.condition_encoder(cond.to(dtype), grid)
            stats = torch.cat(
                (
                    first.mean(-1, True) / scale,
                    current.mean(-1, True) / scale,
                    bulk / scale,
                    dt * scale / grid.lx,
                    grid.fluid_mask.sum(-1).amin().expand_as(speed) / grid.ny,
                ),
                -1,
            )
            features = torch.cat((*[f.flatten(-3) for f in film], stats.to(dtype)), -1)
            logits = self.gates(features.tanh()).to(cells)
            rate, blend, memory = logits[..., :3].sigmoid().chunk(3, -1)
            trace = memory * first + (1 - memory) * current
            if cavity:
                # Prefer the measured operating point when the lid differs by
                # an order of magnitude from the reported speed.
                confidence = 1 / (1 + (first / scale).square())
                fraction = blend * confidence * (dt * scale / grid.dy).tanh()
                prescribed = trace + fraction * (nominal - trace)
            else:
                # A contraction or a partial inlet can lower the effective
                # operating flux. Initialize the learned correction at unity.
                effective = 1.2 * (math.log(5) + logits[..., 3:]).sigmoid()
                operating_mean = effective * nominal.sum(-1, True) / count
                capacity = (0.1 + 1.7 * rate) * scale.square() * dt / grid.lx
                throughput = bulk + capacity * ((operating_mean - bulk) / capacity).tanh()
                # Interpolate centered profiles separately from throughput.
                # Scale nonuniformity down at startup to avoid large backflow.
                shape = trace + blend * (nominal - trace)
                variation = shape - port * (shape.sum(-1, True) / count)
                amplitude = (throughput / scale).abs().clamp_max(1)
                prescribed = throughput * port + amplitude * variation
        if cavity:
            flux = measured
        else:
            inlet = prescribed[..., None, :] * grid.dirichlet[0]
            flux = balance_mac_boundary_flux(
                (inlet + measured[0] * grid.outlet[0], measured[1]), grid
            )
        return flux, prescribed, first, current

    def forward(
        self, u_collocated: Tensor, cond: Tensor, grid: MaskedMACGrid, dt: float = 0.1
    ) -> MAC:
        """Return normal traces on staggered faces with zeros in the interior."""
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        return self.calibrate(u_collocated, cond, grid.to(u_collocated.device), dt)[0]


_geometry_cache: WeakKeyDictionary[MaskedMACGrid, Tensor] = WeakKeyDictionary()


def _geometry_channels(grid: MaskedMACGrid) -> Tensor:
    """Static features including physical L1 distance to the nearest solid/wall cell."""
    if grid not in _geometry_cache:
        driven = _boundary_cells(grid.dirichlet)
        wall = _boundary_cells(grid.solid) | ~grid.fluid_mask
        if grid.name == "cavity":
            wall = wall | driven
        distance = (~wall).double() * (grid.lx + grid.ly)
        # Two linear scans per axis compute the separable distance transform.
        for axis, h in enumerate((grid.dx, grid.dy)):
            idx = torch.arange(distance.size(axis), device=grid.device, dtype=distance.dtype)
            offset = h * idx.unsqueeze(1 - axis)
            left = (distance - offset).cummin(axis).values + offset
            right = (distance + offset).flip(axis).cummin(axis).values.flip(axis) - offset
            distance = torch.minimum(left, right)
        x, y = (torch.linspace(-1, 1, n, device=grid.device) for n in (grid.nx, grid.ny))
        _geometry_cache[grid] = torch.stack(
            (
                grid.fluid_mask,
                driven,
                _boundary_cells(grid.outlet),
                *torch.meshgrid(x, y, indexing="ij"),
                distance / min(grid.lx, grid.ly),
            )
        )
    return _geometry_cache[grid]


class _OperatorV3(nn.Module):
    """Three-resolution residual U-Net or three full-grid spectral blocks."""

    def __init__(self, channels: int, modes: int, fno: bool):
        super().__init__()
        if min(channels, modes) < 1:
            raise ValueError("channels and modes must be positive")
        self.fno = fno
        self.film = ConditionEncoder(channels)
        self.lift = nn.Conv2d(11, channels, 1 if fno else 3, padding=0 if fno else 1)
        if fno:
            self.layers = nn.ModuleList(_FourierBlock(channels, modes) for _ in range(3))
        else:
            self.down = nn.ModuleList(
                nn.Sequential(_ResidualBlock(channels), nn.Conv2d(channels, channels, 3, 2, 1))
                for _ in range(2)
            )
            self.mix = _FourierBlock(channels, modes)
            self.up = nn.ModuleList(
                nn.Sequential(
                    nn.Conv2d(2 * channels, channels, 3, padding=1), _ResidualBlock(channels)
                )
                for _ in range(2)
            )
            self.decode = nn.Conv2d(channels, channels, 1)
        self.head = nn.Conv2d(channels, 2 if fno else 3, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, inputs: Tensor, cond: Tensor, grid: MaskedMACGrid) -> Tensor:
        dtype = self.lift.weight.dtype
        scale, shift = self.film(cond.to(dtype).reshape(-1, 6), grid)
        scale = 1 + 0.5 * (scale - 1).tanh()
        shift = 0.5 * shift.tanh()

        def activate(z: Tensor) -> Tensor:
            return F.silu(z * scale + shift)

        h = activate(self.lift(inputs.to(dtype).reshape(-1, 11, grid.nx, grid.ny)))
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
                h = activate(up(torch.cat((h, skip), 1)))
            h = F.silu(self.decode(h))
        return self.head(h).to(inputs).reshape(*cond.shape[:-1], -1, grid.nx, grid.ny)


class PxDFluidWorldModelV3(PxDFluidWorldModelV2):
    """Trace-conditioned residual dynamics with a multigrid XL pressure projection.

    The two CFL-limited explicit substeps are a local transport prior. The
    learned increment spans the snapshot, which may cover many CFL intervals.
    As in V2, face states can be float64 while network weights stay float32.
    Rollouts retain only the first observed trace and the predicted state.
    """

    def __init__(
        self,
        latent_channels: int = 48,
        modes: int = 4,
        *,
        use_observed_bc_trace: bool = True,
        channels: int | None = None,
    ):
        nn.Module.__init__(self)
        width = latent_channels if channels is None else channels
        self.operator = _OperatorV3(width, modes, self._fno)
        self.boundary = FluxCalibratedBC(use_observed_bc_trace)

    @property
    def use_observed_bc_trace(self) -> bool:
        return self.boundary.use_observed_bc_trace

    @use_observed_bc_trace.setter
    def use_observed_bc_trace(self, value: bool) -> None:
        self.boundary.use_observed_bc_trace = value

    def _rollout_context(self, u0_mac: MAC, grid: MaskedMACGrid) -> dict[str, Tensor]:
        if grid.name == "cavity":
            trace = _driven_trace(mac_to_collocated(u0_mac), grid)
        else:
            trace = u0_mac[0][..., 0, :]
        return {"initial_trace": trace}

    @staticmethod
    def _transport(
        faces: MAC,
        flux: MAC,
        grid: MaskedMACGrid,
        dt: float,
        speed: Tensor,
        nu: Tensor,
        lid: Tensor | None,
    ) -> MAC:
        diffusion = 2 * nu.amax((-2, -1), True) * (grid.dx**-2 + grid.dy**-2)
        for _ in range(2):
            cfl = (
                faces[0].abs().amax((-2, -1), True) / grid.dx
                + faces[1].abs().amax((-2, -1), True) / grid.dy
                + diffusion
            )
            cells = mac_to_collocated(faces) * grid.fluid_mask
            rate = _transport_rate(faces, cells, nu, speed, grid, lid_profile=lid)
            step = (0.25 / cfl).clamp_max(dt / 2)
            du, dv = collocated_to_mac(rate * step.unsqueeze(-3))
            faces = grid.enforce_bc((faces[0] + du, faces[1] + dv), flux)
        return faces

    def step(
        self,
        u_mac: MAC,
        cond: Tensor,
        grid: MaskedMACGrid,
        dt: float,
        *,
        return_pressure: bool = False,
        xl_state: elliptic_scf.XLSCFState | None = None,
        initial_trace: Tensor | None = None,
    ) -> MAC | tuple[MAC, Tensor]:
        """Advance one snapshot and optionally return the pressure in physical units."""
        if dt <= 0 or not math.isfinite(dt):
            raise ValueError("dt must be finite and positive")
        if cond.shape[-1] != 6 or not cond.isfinite().all() or (cond[..., 1:3] <= 0).any():
            raise ValueError("expected six finite condition values with positive rho and mu")
        if return_pressure and not self._project:
            raise ValueError("the unconstrained baseline has no pressure solve")
        grid = grid.to(u_mac[0].device)
        batch = torch.broadcast_shapes(u_mac[0].shape[:-2], cond.shape[:-1])
        cond = cond.to(u_mac[0]).expand(*batch, 6)
        speed, rho, mu = cond[..., :3].unbind(-1)
        observed = mac_to_collocated(u_mac)
        cavity = grid.name == "cavity"
        if not cavity:
            # collocated_to_mac extends the true edge values onto the ports.
            # Do not blur these traces with the adjacent interior face.
            observed[..., 0, 0, :] = u_mac[0][..., 0, :]
            observed[..., 0, -1, :] = u_mac[0][..., -1, :]
        flux, profile, first, current = self.boundary.calibrate(
            observed, cond, grid, dt, initial_trace
        )
        faces = grid.enforce_bc(u_mac, flux)
        cells = mac_to_collocated(faces) * grid.fluid_mask
        scale = torch.maximum(speed.abs(), first.abs().amax(-1)).clamp_min(1e-3)[..., None, None]
        geometry = _geometry_channels(grid).to(cells)
        traces = torch.stack((profile, first, current), -2).unsqueeze(-1 if cavity else -2)
        inputs = torch.cat(
            (
                cells / scale.unsqueeze(-3),
                geometry.expand(*batch, -1, -1, -1),
                traces * geometry[1] / scale.unsqueeze(-3),
            ),
            dim=-3,
        )
        pred = self.operator(inputs, cond, grid)
        if not self._fno:
            nu = (mu / rho)[..., None, None] + self.sgs_viscosity(pred[..., 2, :, :], scale, grid)
            lid = profile[..., None] if cavity else None
            faces = self._transport(faces, flux, grid, dt, speed, nu * grid.fluid_mask, lid)
        gain = 0.25 * scale * (dt * scale / min(grid.dx, grid.dy)).tanh()
        delta = gain.unsqueeze(-3) * pred[..., :2, :, :].tanh() * grid.fluid_mask
        du, dv = collocated_to_mac(delta)
        tentative = grid.enforce_bc((faces[0] + du, faces[1] + dv), flux)
        if not cavity:
            # Match the same net outlet throughput for all three models. In
            # PxD, outlet faces remain free during the pressure correction.
            balanced = balance_mac_boundary_flux(tentative, grid)
            tentative = tuple(
                torch.where(port, value, old)
                for port, value, old in zip(grid.outlet, balanced, tentative)
            )
        if not self._project:
            return tentative
        solver = MaskedEllipticSCF(grid, preconditioner="multigrid")
        guess = xl_state.step_predict() if xl_state is not None else None
        state, p = solver.project(tentative, flux, rho.reciprocal()[..., None, None], p_init=guess)
        if xl_state is not None:
            xl_state.update(p)
        return (state, p / dt) if return_pressure else state


class UnconstrainedFluidBaselineV3(PxDFluidWorldModelV3):
    """Identical trace, FiLM U-Net and transport prior with projection disabled."""

    _project = False


class FNO2dFluidBaselineV3(PxDFluidWorldModelV3):
    """Capacity-matched FiLM FNO with the same boundary and geometry features."""

    _project = False
    _fno = True


class PxDFluidWorldModelV4(PxDFluidWorldModelV2):
    """FiLM U-Net with a spectral bottleneck and variable-permeability projection.

    The cell field alpha = 1 / (1 + dt * drag) is both an input feature and
    the coefficient in the momentum and pressure updates. Its spatial slopes
    use cell units. Only static grid features are cached. Network weights may
    be float32 with float64 MAC states, or use .double() for gradient checks.
    """

    def __init__(self, channels: int = 16, modes: int = 4, *, latent_channels: int | None = None):
        nn.Module.__init__(self)
        width = channels if latent_channels is None else latent_channels
        self.operator = _ConditionedOperator(width, modes, fno=False, input_channels=12)

    def step(
        self,
        u_mac: MAC,
        cond: Tensor,
        grid: MaskedMACGrid,
        dt: float,
        *,
        alpha: Tensor,
        xl_state: elliptic_scf.XLSCFState | None = None,
        return_pressure: bool = False,
    ) -> MAC | tuple[MAC, Tensor]:
        """Advance a broadcastable batch, optionally returning physical pressure."""
        if dt <= 0 or not math.isfinite(dt):
            raise ValueError("dt must be finite and positive")
        if cond.shape[-1:] != (6,) or not cond.isfinite().all() or (cond[..., 1:3] <= 0).any():
            raise ValueError("expected six finite condition values with positive rho and mu")
        if (
            min(grid.nx, grid.ny) < 2
            or alpha.shape[-2:] != (grid.nx, grid.ny)
            or not alpha.is_floating_point()
            or not ((alpha > 0) & (alpha <= 1)).all()
        ):
            raise ValueError("expected floating (..., nx, ny) alpha in (0, 1], nx and ny >= 2")
        if return_pressure and not self._project:
            raise ValueError("the unconstrained baseline has no pressure solve")

        grid = grid.to(u_mac[0].device)
        batch = torch.broadcast_shapes(u_mac[0].shape[:-2], cond.shape[:-1], alpha.shape[:-2])
        cond = cond.to(u_mac[0]).expand(*batch, 6)
        alpha = alpha.to(u_mac[0])
        a = alpha.expand(*batch, grid.nx, grid.ny)
        speed, rho, mu = cond[..., :3].unbind(-1)
        flux = grid.boundary_flux(speed)
        faces = grid.enforce_bc(u_mac, flux)
        cells = mac_to_collocated(faces) * grid.fluid_mask
        scale = speed.abs().clamp_min(1e-3)[..., None, None]
        geometry = _geometry_channels(grid).to(cells).expand(*batch, -1, -1, -1)
        medium = torch.stack((a, 1 - a, *torch.gradient(a, dim=(-2, -1))), dim=-3)
        inputs = torch.cat((cells / scale.unsqueeze(-3), geometry, medium), dim=-3)
        pred = self.operator(inputs, cond, grid)

        # A local, CFL-limited transport prior plus a learned residual over dt.
        nu = (mu / rho)[..., None, None] + self.sgs_viscosity(pred[..., 2, :, :], scale, grid)
        rate = _transport_rate(faces, cells, nu * grid.fluid_mask, speed, grid)
        cfl = (
            faces[0].abs().amax((-2, -1), True) / grid.dx
            + faces[1].abs().amax((-2, -1), True) / grid.dy
            + 2 * nu.amax((-2, -1), True) * (grid.dx**-2 + grid.dy**-2)
        )
        gain = scale * (2 * dt * scale / min(grid.dx, grid.dy)).tanh()
        delta = rate * (0.4 / cfl).clamp_max(dt).unsqueeze(-3)
        delta = delta + gain.unsqueeze(-3) * pred[..., :2, :, :].tanh() * grid.fluid_mask
        du, dv = collocated_to_mac(delta)
        # Use the same arithmetic face averages as the elliptic operator.
        ax, ay = collocated_to_mac(torch.stack((a, a), -3))
        tentative = ax * (faces[0] + du), ay * (faces[1] + dv)
        if not self._project:
            return grid.enforce_bc(tentative, flux)

        solver = MaskedEllipticSCF(grid, preconditioner="multigrid")
        guess = xl_state.step_predict() if xl_state is not None else None
        state, impulse = solver.project(tentative, flux, alpha=alpha, p_init=guess)
        if xl_state is not None:
            xl_state.update(impulse)
        return (state, impulse * rho[..., None, None] / dt) if return_pressure else state

    def forward(
        self, u_mac: MAC, cond: Tensor, grid: MaskedMACGrid, dt: float, *, alpha: Tensor
    ) -> MAC:
        return self.step(u_mac, cond, grid, dt, alpha=alpha)

    def rollout(
        self,
        u0_mac: MAC,
        cond: Tensor,
        grid: MaskedMACGrid,
        steps: int,
        dt: float,
        *,
        alpha: Tensor,
        return_pressure: bool = False,
        xl_state: elliptic_scf.XLSCFState | None = None,
    ) -> MAC | tuple[MAC, Tensor]:
        """Stack frames on axis -3. A fresh XL history is used unless supplied."""
        return self._rollout(u0_mac, cond, grid, steps, dt, return_pressure, xl_state, alpha=alpha)


class UnconstrainedFluidBaselineV4(PxDFluidWorldModelV4):
    """Same network, permeability drag and face boundary data, without pressure projection."""

    _project = False


def jacobian_matching_loss(
    predicted_pairs: Tensor, reference_pairs: Tensor, *, epsilon: float = 0.01
) -> Tensor:
    """Mean relative squared error of central-difference velocity tangents.

    Inputs have shape (batch, directions, 2, ...), plus perturbation first.
    For V5 the three directions are log viscosity, log inlet speed and a
    spatial perturbation of geometry alpha. Normalize separately for each
    sample and direction so a large inflow response cannot hide a small
    viscosity response. A floor of 1e-6 in RMS handles zero tangents.

    Differentiating the two velocity evaluations with respect to network
    weights uses only first derivatives of the implicit pressure solve.
    """
    if predicted_pairs.shape != reference_pairs.shape or predicted_pairs.ndim < 4:
        raise ValueError("expected matching (batch, directions, 2, ...) tensors")
    if predicted_pairs.shape[2] != 2 or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("expected plus/minus pairs and a positive finite epsilon")

    def tangent(pairs: Tensor) -> Tensor:
        plus, minus = pairs.unbind(2)
        return (plus - minus).flatten(2) / (2 * epsilon)

    prediction, target = tangent(predicted_pairs), tangent(reference_pairs.detach())
    mse = (prediction - target).square().mean(-1)
    return (mse / target.square().mean(-1).clamp_min(1e-12)).mean()


class PxDFluidWorldModelV5(nn.Module):
    """Learn a closure for both explicit stages of the porous MUSCL integrator.

    Two vector heads have advective and viscous acceleration scales. In
    particular, the viscous branch has an explicit mu dependence in addition
    to the FiLM conditioning. Alpha encodes geometry, independent of dt.
    Pass None as u0_mac to start from the differentiable weighted projection.
    """

    _project = True

    def __init__(self, channels: int = 16, modes: int = 4):
        super().__init__()
        self.operator = _ConditionedOperator(channels, modes, False, input_channels=12, outputs=4)

    def prepare(
        self,
        grid: MaskedMACGrid,
        cond: Tensor,
        alpha: Tensor,
        dt: float,
        *,
        alpha_min: float = 0.01,
        kappa_max: float = 1e5,
        power: float = 3.0,
        advection_scheme: oracle_ns2d.AdvectionScheme = "muscl",
        solver: MaskedEllipticSCF | None = None,
    ) -> oracle_ns2d.BrinkmanIMEXRK2:
        """Build the projection plans and features for this trial only."""
        if cond.shape[-1:] != (6,):
            raise ValueError("expected six condition values")
        if min(grid.nx, grid.ny) < 2 or alpha.shape[-2:] != (grid.nx, grid.ny):
            raise ValueError("expected (..., nx, ny) alpha with nx and ny >= 2")
        grid = grid.to(alpha.device)
        batch = torch.broadcast_shapes(cond.shape[:-1], alpha.shape[:-2])
        cond = cond.to(alpha).expand(*batch, 6)
        chi = oracle_ns2d.occupancy(alpha, alpha_min).expand(*batch, grid.nx, grid.ny)
        geometry = _geometry_channels(grid).to(cond).expand(*batch, -1, -1, -1)
        medium = torch.stack((1 - chi, chi, *torch.gradient(chi, dim=(-2, -1))), dim=-3)
        speed, rho, mu = cond[..., :3].unbind(-1)
        h = min(grid.dx, grid.dy)
        scale = speed.abs().clamp_min(1e-3)[..., None, None, None]
        viscous_rate = (mu / rho)[..., None, None, None] / h**2

        def correction(faces: MAC) -> MAC:
            cells = mac_to_collocated(faces)
            inputs = torch.cat((cells / scale, geometry, medium), dim=-3)
            adv, visc = self.operator(inputs, cond, grid).tanh().chunk(2, dim=-3)
            rate = scale * (scale * adv / h + 3 * viscous_rate * visc)
            return collocated_to_mac(rate * grid.fluid_mask)

        return oracle_ns2d.BrinkmanIMEXRK2(
            grid,
            cond,
            alpha,
            dt,
            alpha_min=alpha_min,
            kappa_max=kappa_max,
            power=power,
            advection_scheme=advection_scheme,
            project=self._project,
            correction=correction,
            solver=solver,
        )

    def step(
        self,
        u_mac: MAC,
        cond: Tensor,
        grid: MaskedMACGrid,
        dt: float,
        *,
        alpha: Tensor,
        return_pressure: bool = False,
        **kwargs,
    ) -> MAC | tuple[MAC, Tensor]:
        """Advance one interval, optionally returning the final stage pressure."""
        batch = torch.broadcast_shapes(u_mac[0].shape[:-2], cond.shape[:-1])
        cond = cond.expand(*batch, -1)
        stepper = self.prepare(grid, cond, alpha.to(u_mac[0]), dt, **kwargs)
        return stepper.step(u_mac, return_pressure=return_pressure)

    def forward(
        self, u_mac: MAC, cond: Tensor, grid: MaskedMACGrid, dt: float, *, alpha: Tensor, **kwargs
    ) -> MAC:
        return self.step(u_mac, cond, grid, dt, alpha=alpha, **kwargs)

    def rollout(
        self,
        u0_mac: MAC | None,
        cond: Tensor,
        grid: MaskedMACGrid,
        steps: int,
        dt: float,
        *,
        alpha: Tensor,
        return_pressure: bool = False,
        **kwargs,
    ) -> MAC | tuple[MAC, Tensor]:
        """Reuse one trial's plans across all post-step states stacked on axis -3."""
        if steps < 1:
            raise ValueError("rollout needs at least one step")
        if u0_mac is not None:
            batch = torch.broadcast_shapes(u0_mac[0].shape[:-2], cond.shape[:-1])
            cond = cond.expand(*batch, -1)
            alpha = alpha.to(u0_mac[0])
        stepper = self.prepare(grid, cond, alpha, dt, **kwargs)
        state = stepper.initial_state() if u0_mac is None else u0_mac
        frames, pressures = [], []
        for _ in range(steps):
            if return_pressure:
                state, pressure = stepper.step(state, return_pressure=True)
                pressures.append(pressure)
            else:
                state = stepper.step(state)
            frames.append(state)
        u, v = zip(*frames)
        trajectory = torch.stack(u, -3), torch.stack(v, -3)
        return (trajectory, torch.stack(pressures, -3)) if return_pressure else trajectory


class UnconstrainedFluidBaselineV5(PxDFluidWorldModelV5):
    """Same initialization and closure, omitting all dynamical pressure solves."""

    _project = False
