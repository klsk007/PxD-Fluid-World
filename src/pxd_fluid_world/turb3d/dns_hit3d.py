"""Dealiased Fourier DNS on the periodic cube [0, 2π)³.

Fields have shape (..., 3, n, n, n). Fourier coefficients use forward
normalization and the one-sided rFFT layout along the last dimension.
This convention preserves amplitudes when transferring modes across grids.
"""

from __future__ import annotations

from math import isfinite, pi

import numpy as np
import torch
from torch import Tensor

# G. Comte-Bellot & S. Corrsin, JFM 48 (1971), Tables 3 and 4, 2-inch grid.
# https://courses.washington.edu/mengr544/handouts-12/comtebellot-jfm-71.pdf#page=26
# k in rad/cm, E(k) in cm³/s². Only measured points are included.
# fmt: off
_K_CM = (
    0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 1., 1.5, 2.,
    2.5, 3., 4., 6., 8., 10., 12.5, 15., 17.5, 20.,
)
_CBC_CGS = {
    42: (_K_CM[1:], (
        129., 230., 322., 435., 457., 380., 270., 168., 120., 89.,
        70.3, 47., 24.7, 12.6, 7.42, 3.96, 2.33, 1.34, 0.8,
    )),
    98: (_K_CM[1:], (
        106., 196., 195., 202., 168., 127., 79.2, 47.8, 34.6, 28.6,
        23.1, 14.3, 5.95, 2.23, 0.9, 0.363, 0.162, 0.066, 0.033,
    )),
    171: (_K_CM[:-2], (
        49.7, 92., 120., 125., 98., 81.5, 60.2, 39.4, 24.1, 16.5,
        12.5, 9.12, 5.62, 1.69, 0.52, 0.161, 0.052, 0.0141,
    )),
}
# fmt: on

# Reference units map the smallest measured initial k to Fourier mode one
# and the measured initial single-component rms velocity to unity.
CBC_LENGTH_CM = 5.0
CBC_SPEED_CM_S = 22.2
# ν from Table 4, u' λ / Re_λ ≈ 0.15 cm²/s. Eight steps per unit of U₀t/M.
CBC_NU = 0.15 / (CBC_LENGTH_CM * CBC_SPEED_CM_S)
CBC_DT = (5.08 / 1000) * (CBC_SPEED_CM_S / CBC_LENGTH_CM) / 8
CBC_ENERGY = {
    station: 1.5 * (rms / CBC_SPEED_CM_S) ** 2
    for station, rms in ((42, 22.2), (98, 12.8), (171, 8.95))
}


def cbc_spectrum(station: int) -> tuple[Tensor, Tensor]:
    """Dimensionless (k, E) for station U₀t/M = 42, 98 or 171."""
    k, energy = _CBC_CGS[station]
    return (
        torch.tensor(k, dtype=torch.float64) * CBC_LENGTH_CM,
        torch.tensor(energy, dtype=torch.float64) / (CBC_LENGTH_CM * CBC_SPEED_CM_S**2),
    )


def inertial_slope(spectrum: Tensor, k_min: int = 4, k_max: int = 10) -> Tensor:
    """OLS exponent α of E(k) ∝ k^(-α) over inclusive, nonzero shell indices."""
    if not 1 <= k_min < k_max < spectrum.shape[-1]:
        raise ValueError("invalid inertial fit interval")
    k = torch.arange(k_min, k_max + 1, device=spectrum.device, dtype=spectrum.dtype)
    x = k.log()
    x = x - x.mean()
    return -(x * spectrum[..., k_min : k_max + 1].log()).sum(-1) / x.square().sum()


class HIT3D:
    """Rotational-form Navier–Stokes with integrating-factor Kutta RK3.

    Positive `forcing` specifies constant energy input per unit mass per
    unit time through negative damping confined to 0 < |k| ≤ 2. For CBC
    decay construct with `nu=CBC_NU, forcing=0` and use `dt=CBC_DT`.
    """

    def __init__(
        self,
        n: int = 128,
        nu: float = 0.005,
        forcing: float = 0.6,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float64,
    ):
        if n < 4 or n % 2:
            raise ValueError("n must be even and at least 4")
        if nu < 0 or forcing < 0 or not isfinite(nu + forcing):
            raise ValueError("viscosity and forcing must be finite and nonnegative")
        self.n, self.nu, self.forcing = n, nu, forcing
        self.device, self.dtype = torch.device(device), dtype
        self.shape = (n, n, n)
        self.padded = (3 * n // 2,) * 3
        k = torch.fft.fftfreq(n, d=1 / n, device=device, dtype=dtype).round()
        kz = torch.fft.rfftfreq(n, d=1 / n, device=device, dtype=dtype).round()
        self.kx, self.ky, self.kz = k[:, None, None], k[None, :, None], kz[None, None, :]
        self.k2 = self.kx.square() + self.ky.square() + self.kz.square()
        self._inv = self.k2.clamp_min(1).reciprocal()
        # Removing Nyquist planes makes odd derivatives Hermitian on even grids.
        self._keep = (self.kx != -n // 2) & (self.ky != -n // 2) & (self.kz != n // 2)
        self._shell = self.k2.sqrt().round().long()
        self._weight = torch.where((kz == 0) | (kz == n // 2), 1, 2).to(dtype)
        self._forced = ((self.k2 > 0) & (self.k2 <= 4) & self._keep).to(dtype)
        self._viscous_dt = None

    @staticmethod
    def fft(u: Tensor) -> Tensor:
        return torch.fft.rfftn(u, dim=(-3, -2, -1), norm="forward")

    def ifft(self, q: Tensor) -> Tensor:
        return torch.fft.irfftn(q, s=self.shape, norm="forward")

    def _dot(self, q: Tensor) -> Tensor:
        x, y, z = q.unbind(-4)
        return self.kx * x + self.ky * y + self.kz * z

    def project_hat(self, q: Tensor) -> Tensor:
        """Orthogonal spectral Leray projection, preserving the mean mode."""
        phi = self._dot(q) * self._inv
        x, y, z = q.unbind(-4)
        return (
            torch.stack((x - self.kx * phi, y - self.ky * phi, z - self.kz * phi), -4) * self._keep
        )

    def project(self, u: Tensor) -> Tensor:
        return self.ifft(self.project_hat(self.fft(u)))

    def divergence(self, u: Tensor) -> Tensor:
        return self.ifft(1j * self._dot(self.fft(u) * self._keep))

    def curl_hat(self, q: Tensor) -> Tensor:
        x, y, z = q.unbind(-4)
        return 1j * torch.stack(
            (self.ky * z - self.kz * y, self.kz * x - self.kx * z, self.kx * y - self.ky * x),
            -4,
        )

    def vorticity(self, u: Tensor) -> Tensor:
        return self.ifft(self.curl_hat(self.fft(u) * self._keep))

    def _pad(self, q: Tensor) -> Tensor:
        """Zero-pad both FFT axes at the sign change and the rFFT axis at the end."""
        m, h = self.padded[0], self.n // 2
        out = q.new_zeros((*q.shape[:-3], m, m, m // 2 + 1))
        for i in (slice(h), slice(1 - h, None)):
            for j in (slice(h), slice(1 - h, None)):
                out[..., i, j, :h] = q[..., i, j, :h]
        return out

    def _crop(self, q: Tensor) -> Tensor:
        h = self.n // 2
        q = torch.cat((q[..., :h, : h + 1], q[..., -h:, : h + 1]), -2)
        return torch.cat((q[..., :h, :, :], q[..., -h:, :, :]), -3)

    def force_hat(self, q: Tensor) -> Tensor:
        if not self.forcing:
            return torch.zeros_like(q)
        band = q * self._forced
        power = (band.abs().square() * self._weight).sum((-4, -3, -2, -1), keepdim=True)
        return band * (self.forcing / power.clamp_min(torch.finfo(self.dtype).eps))

    def thermostat(self, q: Tensor, target: Tensor | float) -> Tensor:
        """Supply the energy deficit in 0 < |k| <= 2 only, after a free step.

        The low band retains its phases and relative modal energies. No
        fitted shell (4 through 10) is actuated. If the unforced modes
        already exceed the target, drain at most the entire forced band.
        """
        density = 0.5 * q.abs().square().sum(-4, keepdim=True) * self._weight
        dims = (-3, -2, -1)
        deficit = target - density.sum(dims, keepdim=True)
        low = (density * self._forced).sum(dims, keepdim=True)
        factor = (1 + deficit / low.clamp_min(1e-16)).clamp_min(1e-16).sqrt()
        return q * (1 + (factor - 1) * self._forced)

    def nonlinear_hat(self, q: Tensor) -> Tensor:
        """Compute P(u × ω) on the 3/2 mesh, then add low-mode forcing."""
        padded = self._pad(torch.cat((q, self.curl_hat(q)), -4))
        u, omega = torch.fft.irfftn(padded, s=self.padded, norm="forward").chunk(2, -4)
        cross = torch.linalg.cross(u, omega, dim=-4)
        rhs = self.project_hat(self._crop(self.fft(cross)))
        return rhs + self.force_hat(q) if self.forcing else rhs

    def step_hat(self, q: Tensor, dt: float) -> Tensor:
        """Advance one projected spectral state. Keep states spectral between outputs."""
        if dt <= 0 or not isfinite(dt):
            raise ValueError("dt must be finite and positive")
        if self._viscous_dt != dt:
            self._half = torch.exp((-0.5 * dt * self.nu) * self.k2)
            self._full = self._half.square()
            self._viscous_dt = dt
        # Kutta RK3 applied to exp(ν|k|²t) q. Combine exponentials before
        # evaluation to avoid multiplying by a growing integrating factor.
        a = self.nonlinear_hat(q)
        b = self.nonlinear_hat(self._half * (q + (0.5 * dt) * a))
        c = self.nonlinear_hat(self._full * (q - dt * a) + (2 * dt) * self._half * b)
        return self.project_hat(
            self._full * (q + (dt / 6) * a) + (dt / 6) * (4 * self._half * b + c)
        )

    def step(self, u: Tensor, dt: float) -> Tensor:
        return self.ifft(self.step_hat(self.project_hat(self.fft(u)), dt))

    @staticmethod
    def kinetic_energy(u: Tensor) -> Tensor:
        return 0.5 * u.square().sum(-4).mean((-3, -2, -1))

    def _spectrum_hat(self, q: Tensor) -> Tensor:
        density = 0.5 * q.abs().square().sum(-4) * self._weight
        shells = self._shell.expand_as(density).flatten(-3)
        totals = density.new_zeros((*density.shape[:-3], self.n))
        return totals.scatter_add(-1, shells, density.flatten(-3))

    def spectrum(self, u: Tensor) -> Tensor:
        """Unit-width radial shells. Sum including k=0 equals kinetic energy."""
        return self._spectrum_hat(self.fft(u))

    def cbc_initial_hat(self, seed: int, radial_power: float) -> Tensor:
        """Resolve CBC-42 shell integrals, including the origin-to-first-bin gap.

        Use midpoint quadrature of log-interpolated E(k), with a k²
        continuation below the first measured point. All resolved shells
        together carry the Table 4 kinetic energy. Within a shell there are
        more modes near the outer edge. A radial population weight allows
        calibrating this sub-bin ambiguity without changing any bin total.
        """
        if self.forcing:
            raise ValueError("CBC decay requires zero forcing")
        kc, ec = (t.numpy() for t in cbc_spectrum(42))
        edges = np.arange(0.5, self.n / 2, 1.0)
        edges[0] = 0
        k = edges[:-1, None] + np.diff(edges)[:, None] * ((np.arange(128) + 0.5) / 128)
        e = np.exp(np.interp(np.log(k), np.log(kc), np.log(ec), right=-np.inf))
        integrals = (e * np.minimum(k / kc[0], 1) ** 2).mean(1) * np.diff(edges)
        target = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        target[1 : self.n // 2] = torch.as_tensor(integrals * (CBC_ENERGY[42] / integrals.sum()))
        q = self.fft(self.initialize(seed)) * self._keep
        radius = self.k2.clamp_min(1).sqrt() / self._shell.clamp_min(1)
        exponent = torch.where(self._shell <= 3, radial_power, 2.0)
        return self.match_shells(q * radius.pow(-0.5 * exponent), target)

    def match_shells(self, q: Tensor, target: Tensor) -> Tensor:
        """Restore shell magnitudes during preconditioning *before* station 42."""
        scale = (target / self._spectrum_hat(q).clamp_min(1e-30)).sqrt()
        return q * scale[self._shell]

    def initialize(self, seed: int = 0) -> Tensor:
        """Solenoidal random phases with CBC-42 shape or low-k forced startup.

        CBC uses log-linear interpolation inside the measured range and
        normalizes the resolved shells to the measured Table 4 total K.
        Forced spin-up starts from a low-k Gaussian, with no imposed power law.
        """
        generator = torch.Generator(device=self.device).manual_seed(seed)
        noise = torch.randn(
            (3, *self.shape), generator=generator, device=self.device, dtype=self.dtype
        )
        q = self.project_hat(self.fft(noise))
        k = np.arange(1, self.n // 2, dtype=np.float64)
        if self.forcing:
            shape = k**4 * np.exp(-0.5 * k**2)
        else:
            kc, ec = cbc_spectrum(42)
            shape = np.exp(
                np.interp(np.log(k), np.log(kc.numpy()), np.log(ec.numpy()), right=-np.inf)
            )
        target = torch.zeros(self.n, dtype=self.dtype, device=self.device)
        target[1 : self.n // 2] = torch.as_tensor(shape * (CBC_ENERGY[42] / shape.sum()))
        scale = (target / self._spectrum_hat(q).clamp_min(torch.finfo(self.dtype).tiny)).sqrt()
        return self.ifft(q * scale[self._shell])

    def diagnostics(self, u: Tensor) -> dict[str, float]:
        """Single-snapshot statistics. Ω = ⟨|ω|²⟩/2 and ε = 2νΩ."""
        q = self.fft(u)
        e = self._spectrum_hat(q)
        energy = e.sum()
        omega = self.curl_hat(q * self._keep)
        enstrophy = 0.5 * (omega.abs().square() * self._weight).sum()
        eps = 2 * self.nu * enstrophy
        rms2 = 2 * energy / 3
        k = torch.arange(1, self.n, dtype=u.dtype, device=u.device)
        integral_scale = (3 * pi / 4) * (e[1:] / k).sum() / energy
        return {
            "energy": float(energy),
            "enstrophy": float(enstrophy),
            "dissipation": float(eps),
            "re_lambda": float(rms2 * (15 / (self.nu * eps)).sqrt()),
            "divergence": float(self.ifft(1j * self._dot(q * self._keep)).abs().amax()),
            "kmax_eta": float((self.n // 2 - 1) * (self.nu**3 / eps) ** 0.25),
            "turnover_time": float(integral_scale / rms2.sqrt()),
        }
