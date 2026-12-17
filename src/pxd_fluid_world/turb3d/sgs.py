"""Statistical and neural subgrid closures on the compressed velocity grid."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .dns_channel3d import ChannelDNS


def _positive(x, constrained):
    # Match value and derivative at the origin in the signed ablation.
    return 2 * x.sigmoid() if constrained else 1 + 0.5 * x


class MultibandSGS(nn.Module):
    """Learn departures from low-order training-set moments.

    Stationary systems use Reynolds averaging (plane statistics or shell
    fractions). For freely decaying HIT the independent variable for the
    closure is resolved energy, never time, frame number or a station ID.
    """

    def __init__(self, channels, grid, device):
        super().__init__()
        channel = isinstance(grid, ChannelDNS)
        n = grid.ny if channel else grid.n
        self.register_buffer("moments", torch.zeros(4, n, device=device, dtype=torch.float64))
        self.register_buffer("flux", torch.zeros(2, device=device, dtype=torch.float64))
        self.register_buffer("fitted", torch.zeros((), device=device, dtype=torch.float64))
        self.kernel = nn.Parameter(torch.randn(3, 3, device=device) * 0.1)
        self.lift = nn.Conv3d(channels + 3, 32, 1, device=device)
        if channel:
            self.local = nn.Sequential(
                nn.Conv3d(
                    32, 32, (3, 1, 3), padding=(1, 0, 1), padding_mode="circular", device=device
                ),
                nn.SiLU(),
                nn.Conv3d(32, 32, (1, 3, 1), padding=(0, 1, 0), device=device),
            )
        else:
            self.local = nn.Conv3d(32, 32, 3, padding=1, padding_mode="circular", device=device)
        self.out = nn.Conv3d(32, channels + 3, 1, device=device)
        nn.init.normal_(self.out.weight, std=0.02)
        nn.init.zeros_(self.out.bias)

    @torch.no_grad()
    def fit_moments(self, velocities, grid, dt, pressure=1.0):
        """Fit closure priors using a chronological *training-only* sequence."""
        if isinstance(grid, ChannelDNS):
            values = []
            for u in velocities:
                x = grid.ifft(grid.fft(u) * grid.keep)
                values.append(torch.cat((x[:1].mean((1, 3)), x.var((1, 3), correction=0))))
            stats = torch.stack(values).mean(0)
            # The second component lives at upper faces (last face is a wall).
            folded = (stats + stats.flip(1)) * 0.5
            folded[2, :-1] = (stats[2, :-1] + stats[2, :-1].flip(0)) * 0.5
            folded[2, -1] = 0
            # In statistical equilibrium the two-wall average shear balances
            # the imposed pressure force. Correct the short-sample prior only
            # in the inner layer. The actual evolving shear remains free.
            stress = grid.nu * grid.wall_gradient.dot(folded[0])
            depth = (1 - grid.y.abs()) / grid.nu
            folded[0] *= 1 + (pressure / stress.clamp_min(1e-8) - 1) * (-depth / 12).exp()
            self.moments.copy_(folded)
        else:
            e = torch.stack(
                [
                    grid._spectrum_hat(grid.fft(u) * (grid.k2 < (grid.n / 2) ** 2))
                    for u in velocities
                ]
            )
            k = e.sum(1)
            # Least-squares conditional log shell fraction and log(-dK/dt).
            log_frac = ((e / k[:, None]).clamp_min(1e-14)).log()
            self.moments[0].copy_((e.mean(0) / k.mean()).clamp_min(1e-14).log())
            if not grid.forcing:

                def fit(x, y):
                    a = torch.stack((torch.ones_like(x), x), 1)
                    return torch.linalg.lstsq(a.cpu(), y.cpu()).solution

                self.moments[:2].copy_(fit(k.log(), log_frac))
                lag = min(6, len(k) - 1)
                rate = (k[:-lag] - k[lag:]) / (dt * lag)
                center = (k[:-lag] + k[lag:]) / 2
                self.flux.copy_(fit(center.log(), rate.clamp_min(1e-8).log()))
        self.fitted.fill_(1)

    def hit_rates(self, grid, q, logits, constrained):
        """Return modal SGS damping and the total resolved kinetic energy.

        Intermediate shells can exchange energy with subgrid scales. Above
        shell 12 the constrained contribution is purely dissipative. Normalize
        the free-decay hyperviscosity by the remaining turbulent energy flux.
        """
        e = grid._spectrum_hat(q)
        k = e.sum(-1, keepdim=True).clamp_min(1e-12)
        a, b = self.moments[:2].to(e)
        ref = a + b * k.log()
        index = grid._shell
        r = grid.k2 / (grid.n / 2) ** 2
        f = self.fitted.to(e)
        mismatch = f * (ref - ((e / k).clamp_min(1e-14)).log())
        gains = _positive(logits, constrained)
        # The head indexes three successive bands. Limit positive production
        # to finite rates even when a shell is nearly empty.
        bands = (index >= 7).long() + (index >= 10).long()
        transfer = (0.3 * logits[:, :3] + 0.5 * gains[:, 3:]).tanh()
        back = (
            0.35 * transfer[:, bands]
            + (5 if grid.forcing else 2) * (mismatch[:, index] * 1.5).tanh()
        )
        back = back * ((index >= 4) & (index <= 12))
        density = q.abs().square().sum(1) * grid._weight
        dims = (-3, -2, -1)
        grad = (density * grid.k2).sum(dims, keepdim=True)
        smag = (0.12 * 2 * math.pi / grid.n) ** 2 * (grad + 1e-16).sqrt()
        hyper = r.square() * grid.k2
        if grid.forcing:
            sink = smag * (0.1 * grid.k2 + 2.5 * hyper)
        else:
            intercept, exponent = self.flux.to(k)
            eps = (intercept + exponent * k.log()).exp()[:, :, None, None]
            production = (density * back).sum(dims, keepdim=True)
            budget = (eps + production - grid.nu * grad).clamp_min(0)
            scale = budget / (density * hyper).sum(dims, keepdim=True).clamp_min(1e-10)
            sink = ((1 - f) * 2 * smag + f * scale) * hyper
        # Learn the SGS flux correction independently of the transfer head.
        damping = sink * _positive(0.5 * logits[:, 3:][:, bands], constrained)
        return (damping - back)[:, None], k[:, :, None, None, None]

    def forward(self, z, q, grid, dt, constrained):
        channel = isinstance(grid, ChannelDNS)
        dims = (-3, -1) if channel else (-3, -2, -1)
        k2 = grid.k_sq if channel else grid.k2
        cutoff = math.pi * grid.nz / grid.lz if channel else grid.n / 2
        r = k2 / cutoff**2
        # Piecewise radial Fourier symbol, with independent component gains.
        bands = (r >= 0.12).long() + (r >= 0.5).long()
        symbol = self.kernel[:, bands].to(z) * r
        filtered = grid.ifft(q * symbol)
        u = z[:, :3]
        if channel:
            mean = q[:, :1, :1, :, :1].real
            shear = (mean * grid.wall_gradient[:, None]).sum(-2, keepdim=True)
            top = (mean.flip(-2) * grid.wall_gradient[:, None]).sum(-2, keepdim=True)
            tau = grid.nu * torch.where(grid.y[:, None] < 0, shear, top)
            yp = (1 - grid.y.abs()[:, None]) / grid.nu
            cond = (torch.exp(-yp / 25), tau - 1, mean / 20)
            u = u - u.mean(dims, keepdim=True)
        else:
            rms = (u.square().mean((1, 2, 3, 4), keepdim=True) + 1e-12).sqrt()
            cond = (rms, torch.full_like(rms, math.log(180 * grid.nu)), rms.log())
        x = torch.cat([u + filtered, z[:, 3:], *(c.expand_as(u[:, :1]) for c in cond)], 1)
        x = self.lift(x.to(self.kernel))
        out = self.out((x + self.local(F.silu(x))).tanh())
        relax = -math.expm1(-dt * (20 if channel else 6))
        memory = torch.lerp(z[:, 3:], out[:, 6:].tanh().to(z), relax)
        heads = out[:, :6].mean(dims, keepdim=True).to(z)
        if not channel:
            rates, energy = self.hit_rates(grid, q, heads.flatten(1), constrained)
            return rates, memory, energy

        gains = _positive(heads, constrained)
        power = q.abs().square().sum(1, keepdim=True) * k2
        grad2 = 2 * power.sum(dims, keepdim=True) - power[..., :1].sum(dims, keepdim=True)
        delta = (grid.lx * grid.lz * grid.h / (grid.nx * grid.nz)) ** (1 / 3)
        scale = (0.09 * delta) ** 2 * (grad2 + 1e-16).sqrt()
        viscosity = (scale * gains[:, :2]).chunk(2, dim=1)

        # A relaxation stress on mean momentum and turbulent fluctuations.
        # Zero net streamwise source so it cannot replace pressure driving.
        prior = self.moments.to(z)[None, :, None, :, None]
        drift = (prior[:, :1] - mean) * gains[:, 2:3]
        drift = drift - (drift * grid.h).sum(-2, keepdim=True) / 2
        var = u.square().mean(dims, keepdim=True)
        imbalance = (prior[:, 1:] - var) / (prior[:, 1:] + var + 1e-5)
        feedback = 35 * drift * grid.force + 22 * gains[:, 3:] * imbalance * u
        return viscosity, memory, self.fitted.to(z) * feedback
