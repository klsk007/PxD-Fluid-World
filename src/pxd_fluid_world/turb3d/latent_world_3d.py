"""Differentiable 3-D velocity/SGS autoencoders and autonomous coarse dynamics.

States have shape (batch, channels, x, y, z). Only the first three channels
represent velocities. The compression factor is a ratio of *spatial sites*,
64 for HIT and 32 for the wall-resolved v0.8 channel. The 12-channel v0.7
configuration is retained for replay. The neural path uses float32 even when velocity,
pressure, spectral transforms and the accumulated state use float64.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .dns_channel3d import ChannelDNS
from .dns_hit3d import HIT3D
from .sgs import MultibandSGS

Shape = tuple[int, int, int]


def _resize_hat(q: Tensor, shape: Shape, channel: bool) -> Tensor:
    """Restrict or zero-pad a forward-normalized real FFT, dropping Nyquists."""
    dims = (-3,) if channel else (-3, -2)
    for dim in dims:
        n = min(q.size(dim), shape[dim]) // 2
        gap = list(q.shape)
        gap[dim] = shape[dim] - 2 * n + 1
        q = torch.cat(
            (q.narrow(dim, 0, n), q.new_zeros(gap), q.narrow(dim, q.size(dim) - n + 1, n - 1)),
            dim,
        )
    n = min(q.size(-1) - 1, shape[-1] // 2)
    return F.pad(q[..., :n], (0, shape[-1] // 2 + 1 - n))


def _interpolate_y(src: ChannelDNS, dst: ChannelDNS) -> Tensor:
    """Four-point Lagrange transfer, including the two zero Dirichlet traces."""

    def matrix(nodes, points, face):
        n = nodes.numel()
        i = (torch.searchsorted(nodes, points) - 2).clamp(0, n - 4)
        idx = i[:, None] + torch.arange(4, device=i.device)
        x = nodes[idx]
        eye = torch.eye(4, dtype=torch.bool, device=i.device)
        diff = (x[:, :, None] - x[:, None, :]).masked_fill(eye, 1)
        coeff = ((points[:, None, None] - x[:, None, :]) / diff).masked_fill(eye, 1)
        out = x.new_zeros(len(i), n).scatter_(1, idx, coeff.prod(-1))
        # v stores the upper face of each cell including the upper wall.
        if face:
            out[:, -1] = 0
            return out[:, 1:]
        return out[:, 1:-1]

    c = matrix(torch.cat((src.faces[:1], src.y, src.faces[-1:])), dst.y, False)
    v = matrix(src.faces, dst.faces[1:], True)
    return torch.stack((c, v, c))[:, None]


class _Autoencoder(nn.Module):
    channel = False

    def __init__(
        self,
        shape: Shape | None = None,
        latent_shape: Shape = (32, 32, 32),
        channels: int = 12,
        *,
        nu: float | None = None,
        forcing: float | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        lx: float = 2 * math.pi,
        lz: float = math.pi,
        stretch: float = 1.6,
    ):
        super().__init__()
        self.shape = shape or ((128, 96, 128) if self.channel else (128,) * 3)
        self.latent_shape = latent_shape
        self.channels = channels
        self.nu = (1 / 180 if self.channel else 0.005) if nu is None else nu
        self.forcing = (1.0 if self.channel else 0.0) if forcing is None else forcing
        self.geometry = dict(lx=lx, lz=lz, stretch=stretch)
        if channels <= 3 or self.nu <= 0 or self.forcing < 0:
            raise ValueError("expected channels > 3, positive nu and nonnegative forcing")
        if not self.channel and (len(set(self.shape)) > 1 or len(set(latent_shape)) > 1):
            raise ValueError("HIT requires cubic grids")
        if (
            len(self.shape) != 3
            or len(latent_shape) != 3
            or any(m < 4 or m % 2 or n % m for n, m in zip(self.shape, latent_shape))
        ):
            raise ValueError("need integer strides and even latent sizes >= 4")
        stride = tuple(n // m for n, m in zip(self.shape, latent_shape))
        self.restrict = nn.Conv3d(3, channels - 3, stride, stride=stride, device=device)
        self.refine = nn.Sequential(
            nn.SiLU(), nn.Conv3d(channels - 3, channels - 3, 1, device=device)
        )
        self.lift = nn.ConvTranspose3d(
            channels, 3, stride, stride=stride, bias=False, device=device
        )
        nn.init.normal_(self.lift.weight, std=0.005)
        self.enhanced = channels >= 20
        if self.enhanced:
            # Sub-pixel residual refinement before the expensive fine-grid FFT.
            self.detail = nn.Sequential(
                nn.Conv3d(channels, 48, 1, device=device),
                nn.SiLU(),
                nn.Conv3d(
                    48,
                    48,
                    3,
                    padding=1,
                    device=device,
                    padding_mode="zeros" if self.channel else "circular",
                ),
                nn.SiLU(),
                nn.Conv3d(48, channels, 1, device=device),
            )
            nn.init.normal_(self.lift.weight, std=0.04)
        self._prepare(torch.empty(0, device=device, dtype=dtype))

    def _prepare(self, u: Tensor) -> None:
        # The projection plans are deterministic functions of dtype/device
        # and geometry. Rebuild after model.to(...) or changing state precision.
        key = u.device, u.dtype
        if getattr(self, "_plan_key", None) == key:
            return
        kw = dict(device=u.device, dtype=u.dtype)
        if self.channel:
            self.fine = ChannelDNS(*self.shape, nu=self.nu, **self.geometry, **kw)
            self.coarse = ChannelDNS(*self.latent_shape, nu=self.nu, **self.geometry, **kw)
            self.down = _interpolate_y(self.fine, self.coarse)
            self.up = _interpolate_y(self.coarse, self.fine)
            self.wall = ((1 - self.fine.y.abs()) / (4 * self.nu)).tanh()[:, None]
        else:
            self.fine = HIT3D(self.shape[0], nu=self.nu, forcing=self.forcing, **kw)
            self.coarse = HIT3D(self.latent_shape[0], nu=self.nu, forcing=self.forcing, **kw)
        if self.enhanced:
            # Smooth the block images, keep resolved HIT shells intact and
            # taper the high end of the subcell bandwidth before projection.
            if self.channel:
                self.envelope = self.fine.keep
            else:
                r = self.fine.k2.sqrt() / (self.coarse.n / 2)
                self.envelope = ((r - 0.96) * 5).clamp(0, 1) * (1 + (r / 1.7) ** 6).rsqrt()
        self._plan_key = key

    def _fluctuation(self, x: Tensor) -> Tensor:
        return x - x.mean((-3, -1), keepdim=True) if self.channel else x

    def encode(self, u: Tensor, *, project: bool = True) -> Tensor:
        """Spectrally restrict velocity and learn unresolved cell-block features."""
        if u.ndim != 5 or u.shape[1:] != (3, *self.shape):
            raise ValueError("expected batch of three-component fine-grid fields")
        self._prepare(u)
        q = _resize_hat(self.fine.fft(u), self.latent_shape, self.channel)
        if self.channel:
            q = self.down.to(q) @ q
        velocity = self.coarse.ifft(self.coarse.project_hat(q) if project else q)
        h = self.restrict(self._fluctuation(u.to(self.restrict.weight)))
        return torch.cat((velocity, (h + self.refine(h)).to(u)), 1)

    def decode(self, z: Tensor) -> Tensor:
        """Spectral prolongation plus a learned residual, then one physical solve."""
        self._prepare(z)
        q = self.coarse.fft(z[:, :3])
        if self.channel:
            q = self.up.to(q) @ q
        q = _resize_hat(q, self.shape, self.channel)
        x = self._fluctuation(z.to(self.lift.weight))
        if self.enhanced:
            x = x + self.detail(x)
            # Remove cell-periodic replicas of the latent DC component.
            x = x - x.mean((-3, -1) if self.channel else (-3, -2, -1), keepdim=True)
        h = self.lift(x).to(z)
        if self.channel:
            h = self._fluctuation(h) * self.wall
        detail = self.fine.fft(h)
        if self.enhanced:
            detail = detail * self.envelope
        return self.fine.ifft(self.fine.project_hat(q + detail))

    def forward(self, u: Tensor) -> Tensor:
        return self.decode(self.encode(u))


class Hit3DLatentAutoencoder(_Autoencoder):
    """Periodic Fourier truncation and learned subcell residual."""


class Channel3DLatentAutoencoder(_Autoencoder):
    """Horizontal Fourier truncation, staggered y transfer and no-slip walls."""

    channel = True


class _SpectralClosure(nn.Module):
    """Radial Fourier multiplier and local residual MLP with log-ν conditioning.

    The two stress heads modulate mixing-length estimates. They control
    Laplacian and scale-selective diffusion in HIT, horizontal and vertical
    fluxes in channel flow. The remaining outputs evolve subcell memory.
    """

    def __init__(self, channels: int, device):
        super().__init__()
        self.kernel = nn.Parameter(torch.randn(2, 3, 1, 1, 1, device=device) * 0.2)
        self.lift = nn.Conv3d(channels + 1, 16, 1, device=device)
        self.local = nn.Conv3d(16, 16, 1, device=device)
        self.out = nn.Conv3d(16, channels - 1, 1, device=device)
        nn.init.normal_(self.out.weight, std=0.02)
        nn.init.zeros_(self.out.bias)

    def forward(self, z: Tensor, q: Tensor, grid, dt: float, positive: bool):
        channel = isinstance(grid, ChannelDNS)
        k2 = grid.k_sq if channel else grid.k2
        cutoff = ((math.pi * grid.nz / grid.lz) if channel else grid.n / 2) ** 2
        r = k2 / cutoff
        a, b = self.kernel.unbind()
        filtered = grid.ifft(q * (r * (a + b * r)))
        h = z.to(self.kernel)
        u, memory = h[:, :3], h[:, 3:]
        if channel:
            u = u - u.mean((-3, -1), keepdim=True)
        cond = torch.full_like(u[:, :1], math.log(180 * grid.nu))
        h = self.lift(torch.cat((u + filtered.to(u), memory, cond), dim=1))
        out = self.out(F.silu(h + self.local(F.silu(h))))
        # Exact relaxation toward the neural residual state, frozen over dt.
        relax = -math.expm1(-dt * (20 if channel else 6))
        memory = memory + relax * (out[:, 2:].tanh() - memory)
        dims = (-3, -1) if channel else (-3, -2, -1)
        logits = out[:, :2].mean(dims, keepdim=True).to(z)
        # Same tangent at zero for the unconstrained ablation, with no sign bound.
        coeff = 2 * logits.sigmoid() if positive else 1 + 0.5 * logits
        # Parseval rms gradient for the mixing-length scale. Nyquists are absent.
        power = q.abs().square().sum(1, keepdim=True) * k2
        grad2 = 2 * power.sum(dims, keepdim=True) - power[..., :1].sum(dims, keepdim=True)
        if channel:
            delta = (grid.lx * grid.lz * grid.h / (grid.nx * grid.nz)) ** (1 / 3)
        else:
            delta = 2 * math.pi / grid.n
        scale = (0.12 * delta) ** 2 * (grad2 + 1e-16).sqrt()
        return (coeff * scale).chunk(2, dim=1), memory.to(z)


def _hit_step(g: HIT3D, q: Tensor, coeff, dt: float, project: bool, energy=None) -> Tensor:
    """Rotational advection (curl gives vortex stretching), IF-RK3 diffusion.

    A spherical spectral truncation confines all nonlinear operations to
    latent sites. v0.8 supplies a net modal rate including backscatter.
    """
    r = g.k2 / (g.n / 2) ** 2
    keep = r < 1
    q = q * keep
    if energy is None:
        a, b = coeff
        coeff = (a + 2 * b * r.square()) * g.k2
    half = (-0.5 * dt * (g.nu * g.k2 + coeff)).exp()
    full = half.square()

    def rate(p):
        u, w = g.ifft(torch.cat((p, g.curl_hat(p)), dim=1)).chunk(2, dim=1)
        f = g.fft(torch.linalg.cross(u, w, dim=1)) * keep
        if g.forcing and energy is None:
            f = f + g.force_hat(p)
        return g.project_hat(f) if project else f

    f = rate(q)
    mid = rate(half * (q + (dt / 2) * f))
    end = rate(full * (q - dt * f) + (2 * dt) * half * mid)
    p = full * (q + (dt / 6) * f) + (dt / 6) * (4 * half * mid + end)
    if g.forcing and energy is not None:
        p = g.thermostat(p, energy)
    return g.ifft(g.project_hat(p) if project else p)


def _wall_sgs(g: ChannelDNS, u: Tensor, nu: Tensor) -> Tensor:
    """Divergence of shared vertical SGS fluxes on the two staggered meshes.

    Summation by parts gives minus viscosity times squared face differences
    in the volume-weighted work. The van Driest factor vanishes at the walls.
    """
    nu = nu * (-torch.expm1(-(1 - g.y.abs())[:, None] / (25 * g.nu))).square()
    a, v, w = u.unbind(1)
    nc = nu[:, 0]
    nf = 0.5 * (nc[..., 1:, :] + nc[..., :-1, :])
    tangent = torch.stack((a, w), 1)
    f = nf[:, None] * tangent.diff(dim=-2) / g.dy
    du, dw = (F.pad(f, (0, 0, 1, 1)).diff(dim=-2) / g.h).unbind(1)
    fv = nc * F.pad(v, (0, 0, 1, 0)).diff(dim=-2) / g.h
    dv = F.pad(fv.diff(dim=-2) / g.dy, (0, 0, 0, 1))
    return torch.stack((du, dv, dw), 1)


def _channel_step(
    g: ChannelDNS, q: Tensor, coeff, dt: float, project: bool, forcing: float, feedback=None
):
    """Projected SSPRK3 in a translating frame with exact Fourier translation."""
    horizontal, vertical = coeff
    # Absorb mean sweeping into a phase rotation to relax the coarse CFL.
    speed = 0.5 * q[:, :1, :1, :, :1].real.amax(-2, keepdim=True)
    shift = speed * g.force
    q = q * g.keep

    def stage(p, weight):
        u = g.ifft(p)
        rate = g.advection(u - shift) + forcing * g.force
        if feedback is not None:
            rate = rate + feedback
        rate = rate + g.nu * g._dy_matrix(g.ly, u) + _wall_sgs(g, u, vertical)
        rhs = g.fft(rate) * g.keep - (g.nu + horizontal) * g.k_sq * p
        trial = (1 - weight) * q + weight * (p + dt * rhs)
        return g.project_hat(trial) if project else trial

    p = stage(stage(stage(q, 1.0), 0.25), 2 / 3)
    phase = (-dt * speed * g.dx).exp()
    return g.ifft(p * phase), phase


class PxD3DLatentWorldModel(nn.Module):
    """Advance autonomous latent macro-steps, decoding only at output frames.

    Use encode, then rollout_latent for each interval between frames,
    and decode on the requested states. dt is the macro interval.
    There is no physical state or pressure history outside the latent tensor.
    """

    constrained = True

    def __init__(
        self,
        system: str = "hit",
        shape: Shape | None = None,
        latent_shape: Shape = (32, 32, 32),
        channels: int = 12,
        *,
        nu: float | None = None,
        forcing: float | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        lx: float = 2 * math.pi,
        lz: float = math.pi,
        stretch: float = 1.6,
    ):
        super().__init__()
        if system not in ("hit", "channel"):
            raise ValueError("system must be 'hit' or 'channel'")
        cls = Channel3DLatentAutoencoder if system == "channel" else Hit3DLatentAutoencoder
        self.autoencoder = cls(
            shape,
            latent_shape,
            channels,
            nu=nu,
            forcing=forcing,
            device=device,
            dtype=dtype,
            lx=lx,
            lz=lz,
            stretch=stretch,
        )
        if self.autoencoder.enhanced:
            self.closure = MultibandSGS(channels, self.autoencoder.coarse, device)
        else:
            self.closure = _SpectralClosure(channels, device)

    @classmethod
    def v080(cls, system="hit", **kwargs):
        """The matched 24-channel benchmark models with wall-resolved y."""
        shape = (32, 48, 32) if system == "channel" else (32,) * 3
        return cls(system, channels=24, latent_shape=shape, **kwargs)

    @torch.no_grad()
    def fit_moments(self, frames, dt):
        """Identify subgrid statistics once, exclusively on training frames."""
        grid = self.autoencoder.coarse
        velocities = (self.encode(u[None])[0, :3].clone() for u in frames)
        self.closure.fit_moments(velocities, grid, dt, self.autoencoder.forcing)

    def encode(self, u: Tensor) -> Tensor:
        return self.autoencoder.encode(u, project=self.constrained)

    def decode(self, z: Tensor) -> Tensor:
        return self.autoencoder.decode(z)

    def latent_divergence(self, z: Tensor) -> Tensor:
        self.autoencoder._prepare(z)
        return self.autoencoder.coarse.divergence(z[:, :3])

    def project_latent(self, z: Tensor) -> Tensor:
        self.autoencoder._prepare(z)
        if not self.constrained:
            return z
        return torch.cat((self.autoencoder.coarse.project(z[:, :3]), z[:, 3:]), dim=1)

    def step_latent(self, z: Tensor, dt: float) -> Tensor:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("expected positive finite macro-step")
        ae = self.autoencoder
        if z.ndim != 5 or z.shape[1:] != (ae.channels, *ae.latent_shape):
            raise ValueError("expected a batch of latent states")
        ae._prepare(z)
        grid = ae.coarse
        q = grid.fft(z[:, :3])
        feedback = None
        if ae.enhanced:
            if not ae.channel:
                q = q * (grid.k2 < (grid.n / 2) ** 2)
            coeff, memory, feedback = self.closure(z, q, grid, dt, self.constrained)
        else:
            coeff, memory = self.closure(z, q, grid, dt, self.constrained)
        if ae.channel:
            u, phase = _channel_step(grid, q, coeff, dt, self.constrained, ae.forcing, feedback)
            memory = grid.ifft(grid.fft(memory) * phase)
        else:
            u = _hit_step(grid, q, coeff, dt, self.constrained, feedback)
        return torch.cat((u, memory), dim=1)

    def rollout_latent(self, z: Tensor, dt: float, steps: int) -> Tensor:
        """Return the final latent state without accessing the decoder."""
        if steps < 1:
            raise ValueError("rollout needs at least one step")
        for _ in range(steps):
            z = self.step_latent(z, dt)
        return z

    def forward(self, u: Tensor, dt: float, steps: int = 1) -> Tensor:
        return self.decode(self.rollout_latent(self.encode(u), dt, steps))


class Unconstrained3DLatentBaseline(PxD3DLatentWorldModel):
    """Same capacity and final physical solve, signed SGS and no latent projection."""

    constrained = False
