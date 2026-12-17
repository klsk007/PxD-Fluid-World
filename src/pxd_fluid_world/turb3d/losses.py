"""Differentiable, per-snapshot diagnostics for training the two 3D models.

All losses are dimensionless. Compare fields before averaging over the batch
so that errors at different times cannot cancel. No measurements from the
experimental tables or the evaluation trajectory enter these objectives.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from .dns_channel3d import ChannelDNS
from .dns_hit3d import HIT3D

_EPS = 1e-12


def _relative_mse(prediction: Tensor, target: Tensor) -> Tensor:
    """Ratio of squared norms along the last axis, then average all samples."""
    mse = (prediction - target).square().mean(-1)
    return (mse / target.square().mean(-1).clamp_min(_EPS)).mean()


def _hit_moments(u: Tensor, dns: HIT3D):
    q = dns.fft(u)
    spectrum = dns._spectrum_hat(q)
    # Use the curl, so Ω is valid even for a compressible prediction.
    omega = dns.curl_hat(q * dns._keep)
    enstrophy = 0.5 * (omega.abs().square() * dns._weight).sum((1, 2, 3, 4))
    return spectrum, spectrum.sum(-1), enstrophy


def _hit_losses(prediction: Tensor, target: Tensor, dns: HIT3D):
    spectrum, k, omega = _hit_moments(prediction, dns)
    ref, kt, omegat = _hit_moments(target, dns)
    e, et = spectrum[:, 1:16], ref[:, 1:16]
    shells = torch.arange(1, e.shape[-1] + 1, device=e.device)
    # Double the weight of the same inertial shells used by inertial_slope.
    weights = 1 + ((shells >= 4) & (shells <= 10)).to(e.dtype)
    log_error = ((e + _EPS).log() - (et + _EPS).log()).square()
    # The tail has its own small weight. A floor relative to total energy
    # prevents almost-empty shells from dominating the resolved-scale fit.
    tail = slice(16, min(49, dns.n // 2))
    floor = (kt[:, None] * 1e-5).clamp_min(_EPS)
    tail_error = ((spectrum[:, tail] + floor).log() - (ref[:, tail] + floor).log()).square()
    return {
        "velocity": _relative_mse(prediction.flatten(1), target.flatten(1)),
        "log_spectrum": ((weights * log_error).sum(-1) / weights.sum()).mean(),
        "energy": ((k - kt) / kt.clamp_min(_EPS)).square().mean(),
        "enstrophy": ((omega - omegat) / omegat.clamp_min(_EPS)).square().mean(),
        "tail": tail_error.sum() / max(1, tail_error.numel()),
    }


def _channel_moments(field: Tensor, dns: ChannelDNS):
    u, v, w = field.unbind(1)
    # Interpolate the staggered wall-normal flux to centers as in
    # compute_channel_statistics. Keep both walls to penalize asymmetric drift.
    v = (v + F.pad(v[..., :-1, :], (0, 0, 1, 0))) * 0.5
    centered = torch.stack((u, v, w), 1)
    profile = centered.mean((2, 4))
    fluctuations = centered - profile[:, :, None, :, None]
    mean = profile[:, 0]
    shear = torch.stack((mean, mean.flip(-1)), 1) @ dns.wall_gradient
    rms = (fluctuations.square().mean((2, 4)) + _EPS).sqrt()
    minus_uv = -(fluctuations[:, 0] * fluctuations[:, 1]).mean((1, 3))
    reynolds = torch.cat((rms, minus_uv[:, None]), 1)
    # Keep (kx, kz) distinct to resolve streak anisotropy. Integrate the
    # energy over y in the stretched-grid volume norm. Use the one-sided
    # multiplicities only when reducing the loss, to count ±kz equally.
    power = dns.fft(fluctuations).abs().square().sum(1)
    spectrum = 0.25 * (power * dns.h).sum(2)
    return mean, shear, reynolds, spectrum


def _channel_losses(prediction: Tensor, target: Tensor, dns: ChannelDNS):
    mean, shear, reynolds, e = _channel_moments(prediction, dns)
    mt, st, rt, et = _channel_moments(target, dns)
    # The horizontal derivative vanishes at DC and the even-grid Nyquist bin.
    weights = 2 - (dns.dz.imag == 0).to(e.dtype).reshape(-1)
    spectral_error = ((e + _EPS).sqrt() - (et + _EPS).sqrt()).square()
    energy = (weights * et).sum((1, 2)).clamp_min(_EPS)
    # Normalize velocity by fluctuation power, excluding the large mean flow.
    variance = rt[:, :3].square().mean((1, 2))
    return {
        "velocity": ((prediction - target).square().mean((1, 2, 3, 4)) / variance).mean(),
        "mean_profile": _relative_mse(mean, mt),
        "wall_shear": _relative_mse(shear, st),
        "reynolds": _relative_mse(reynolds, rt),
        "horizontal_spectrum": ((weights * spectral_error).sum((1, 2)) / energy).mean(),
    }


def physics_losses(
    prediction: Tensor, target: Tensor, dns: HIT3D | ChannelDNS
) -> dict[str, Tensor]:
    """Return unweighted scalar terms for decoded (batch, 3, x, y, z) fields."""
    if prediction.shape != target.shape or target.shape[1:] != (3, *dns.shape):
        raise ValueError("Expected matching batched velocity fields on the DNS grid")
    if isinstance(dns, HIT3D):
        return _hit_losses(prediction, target, dns)
    return _channel_losses(prediction, target, dns)
