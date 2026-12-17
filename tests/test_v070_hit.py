"""Small-grid invariants of the padded 3D spectral solver."""

from math import pi

import pytest
import torch

from pxd_fluid_world.turb3d.dns_hit3d import (
    CBC_DT,
    CBC_ENERGY,
    CBC_NU,
    HIT3D,
    cbc_spectrum,
    inertial_slope,
)


def coordinates():
    axis = torch.arange(16, dtype=torch.float64) * (2 * pi / 16)
    return torch.meshgrid(axis, axis, axis, indexing="ij")


def test_taylor_green_dissipation():
    dns = HIT3D(16, nu=0.01, forcing=0)
    x, y, z = coordinates()
    u = torch.stack((x.sin() * y.cos() * z.cos(), -x.cos() * y.sin() * z.cos(), 0 * z))
    stats = dns.diagnostics(u)
    assert stats["energy"] == pytest.approx(1 / 8)
    assert stats["enstrophy"] == pytest.approx(3 / 8)
    dt = 1e-5
    evolved = dns.step(u, dt)
    assert dns.divergence(evolved).abs().max() < 1e-12
    loss_rate = (stats["energy"] - dns.kinetic_energy(evolved)) / dt
    assert loss_rate.item() == pytest.approx(2 * dns.nu * stats["enstrophy"], rel=1e-6)


def test_product_does_not_fold_back_above_nyquist():
    # The z component of -(u·∇)u is sin(2y) - sin(12x+2y). On the
    # unpadded grid the latter would alias onto the resolved mode (-4,2,0).
    dns = HIT3D(16, forcing=0)
    x, y, z = coordinates()
    u = torch.stack((0 * z, (6 * x).sin(), (6 * x + 2 * y).sin()))
    acceleration = dns.ifft(dns.nonlinear_hat(dns.fft(u)))
    expected = torch.stack((0 * x, 0 * y, (2 * y).sin()))
    torch.testing.assert_close(acceleration, expected, atol=1e-12, rtol=0)


def test_leray_idempotence_parseval_and_injection():
    dns = HIT3D(16)
    u = torch.randn((2, 3, 16, 16, 16), dtype=torch.float64, requires_grad=True)
    v = dns.project(u)
    assert dns.divergence(v).abs().max() < 1e-12
    torch.testing.assert_close(v, dns.project(v))
    torch.testing.assert_close(dns.spectrum(v).sum(-1), dns.kinetic_energy(v))
    acceleration = dns.ifft(dns.nonlinear_hat(dns.fft(v)))
    power = (v * acceleration).sum(-4).mean((-3, -2, -1))
    torch.testing.assert_close(power, torch.full_like(power, dns.forcing))
    dns.kinetic_energy(v).sum().backward()
    assert torch.isfinite(u.grad).all()


def test_cbc_conversion_and_initializer():
    assert CBC_DT * 8 * 129 == pytest.approx(129 * 5.08 / 1000 * 22.2 / 5)
    assert CBC_ENERGY[98] == pytest.approx(1.5 * (12.8 / 22.2) ** 2)
    for station, first in ((42, 129), (98, 106), (171, 49.7)):
        k, spectrum = cbc_spectrum(station)
        assert len(k) == len(spectrum)
        assert spectrum[0] == pytest.approx(first / (5 * 22.2**2))
    dns = HIT3D(16, nu=CBC_NU, forcing=0)
    u = dns.initialize(seed=73)
    spectrum = dns.spectrum(u)
    assert spectrum.sum() == pytest.approx(CBC_ENERGY[42])
    assert spectrum[2] / spectrum[1] == pytest.approx(435 / 129)
    assert dns.kinetic_energy(dns.step(u, CBC_DT)) < spectrum.sum()
    assert dns.divergence(u).abs().max() < 1e-12


def test_inertial_slope_sign_and_interval():
    spectrum = torch.arange(16, dtype=torch.float64).clamp_min(1) ** (-5 / 3)
    spectrum[:4] = 0
    spectrum[11:] = 0
    assert inertial_slope(spectrum) == pytest.approx(5 / 3)
