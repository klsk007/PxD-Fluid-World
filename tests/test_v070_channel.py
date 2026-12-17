"""Channel DNS verification including wall closure and staggered energy identities."""

import pytest
import torch
from torch.nn.functional import pad

from pxd_fluid_world.turb3d.dns_channel3d import (
    ChannelDNS,
    compute_channel_statistics,
    mkm_reference,
)


def test_staggered_projection_and_fluxes():
    dns = ChannelDNS(16, 16, 16)
    rng = torch.Generator().manual_seed(31)
    q = torch.randn(2, 3, *dns.shape, dtype=torch.double, generator=rng, requires_grad=True)
    u = dns.project(q)
    assert dns.divergence(u).abs().max() < 1e-12
    assert all(t.count_nonzero() == 0 for t in dns.wall_traces(u))
    torch.testing.assert_close(dns.project(u), u, rtol=0, atol=1e-12)
    weights = torch.stack((dns.h, pad(dns.dy, (0, 0, 0, 1)), dns.h)).unsqueeze(1)
    assert (u * weights * (q - u)).sum().abs() < 1e-11
    filtered = dns.ifft(dns.fft(u) * dns.keep)
    assert (filtered * weights * dns.advection(filtered)).sum().abs() < 1e-11
    u.square().mean().backward()
    assert torch.isfinite(q.grad).all() and q.grad.norm() > 0


def test_no_slip_poiseuille_from_rest():
    # A stiff CN step is safe here because the profile stays independent of x,z.
    dns = ChannelDNS(16, 16, 16, nu=0.25, dt=0.15)
    target = (1 - dns.y.square()) / (2 * dns.nu)
    u = torch.zeros(3, *dns.shape, dtype=torch.double)
    history = None
    for _ in range(110):
        u, history = dns.step(u, history)
    assert (u[0] - target[:, None]).abs().max() < 1e-3
    assert u[1:].abs().max() < 1e-12
    assert all(t.count_nonzero() == 0 for t in dns.wall_traces(u))
    assert dns.divergence(u).abs().max() < 1e-12
    laminar = dns.poiseuille()
    assert (dns.diffusion(laminar) * dns.nu + dns.force).abs().max() < 1e-12
    stats = compute_channel_statistics(laminar, dns)
    assert stats["u_tau"] == pytest.approx(1)
    assert stats["peak_u_rms"] < 1e-12


def test_dealiased_channel_steps_and_statistics():
    dns = ChannelDNS(16, 16, 16)
    u = dns.turbulent()
    velocity, prev = dns.step(u)
    final, _ = dns.step(velocity, prev)
    assert dns.divergence(final).abs().max() < 1e-12
    assert (dns.fft(final) * (1 - dns.keep)).abs().max() < 1e-12
    stats = compute_channel_statistics(torch.stack((velocity, final)), dns)
    assert stats["peak_u_rms"] > 1.0
    assert max(stats["minus_uv"]) > 0
    assert stats["cf"] == pytest.approx(2 * (stats["u_tau"] / stats["bulk"]) ** 2)
    # A scaled velocity changes the measured wall shear, independently of forcing.
    half = compute_channel_statistics(0.5 * torch.stack((velocity, final)), dns)
    assert half["re_tau"] == pytest.approx(stats["re_tau"] / 2**0.5)


def test_mkm_anchors_and_production_spacing():
    ref = mkm_reference()
    assert ref["re_tau"] == 178.12
    assert ref["peak_y_plus"] == 15.281
    assert 2.6 < ref["peak_u_rms"] < 2.9
    assert 0.008 < ref["cf"] < 0.0083
    # The production y grid can be checked with only four x,z points.
    dns = ChannelDNS(4, 96, 4)
    assert 0 < (1 + dns.y[0]) / dns.nu < 1
