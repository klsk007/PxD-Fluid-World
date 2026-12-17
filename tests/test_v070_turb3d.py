"""Small-grid tests for the 3-D latent models and their conservation properties."""

from unittest.mock import patch

import pytest
import torch

from pxd_fluid_world.turb3d.latent_world_3d import (
    Channel3DLatentAutoencoder,
    Hit3DLatentAutoencoder,
    PxD3DLatentWorldModel,
    Unconstrained3DLatentBaseline,
    _wall_sgs,
)

FP = torch.float64
FINE = (16,) * 3
LATENT = (4,) * 3


def _input():
    return torch.randn(2, 3, *FINE, dtype=FP, requires_grad=True)


def _check_gradients(model, u, output):
    output.square().mean().backward()
    assert u.grad.isfinite().all()
    assert u.grad.abs().max() > 0
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
    assert model.closure.kernel.grad.abs().max() > 0


@pytest.mark.parametrize("system", ["hit", "channel"])
def test_latent_only_continuous_rollout(system):
    model = PxD3DLatentWorldModel(system, FINE, LATENT, dtype=FP)
    ae = model.autoencoder
    u = _input()
    z = model.encode(u)
    assert z.shape == (2, 12, *LATENT)
    assert model.latent_divergence(z).abs().max() < 1e-11
    with patch.object(ae, "decode", wraps=ae.decode) as decode:
        with torch.no_grad():
            with patch.object(ae, "encode", wraps=ae.encode) as encode:
                final = model.rollout_latent(z, dt=0.005, steps=100)
                encode.assert_not_called()
            assert final.isfinite().all()
            assert model.latent_divergence(final).abs().max() < 1e-11
        end = model.rollout_latent(z, dt=0.005, steps=3)
        decode.assert_not_called()
        assert (end[:, :3] - z[:, :3]).abs().max() > 0
        assert (end[:, 3:] - z[:, 3:]).abs().max() > 0
        assert model.latent_divergence(end).abs().max() < 1e-11
        output = model.decode(end)
        decode.assert_called_once()
    assert output.shape == u.shape
    assert ae.fine.divergence(output).abs().max() < 1e-11
    if system == "channel":
        assert all(wall.count_nonzero() == 0 for wall in ae.fine.wall_traces(output))
    _check_gradients(model, u, output)


@pytest.mark.parametrize("system", ["hit", "channel"])
def test_matching_capacity_and_unconstrained_forward_backward(system):
    model = PxD3DLatentWorldModel(system, FINE, LATENT, dtype=FP)
    baseline = Unconstrained3DLatentBaseline(system, FINE, LATENT, dtype=FP)
    baseline.load_state_dict(model.state_dict(), strict=True)
    assert [p.shape for p in baseline.parameters()] == [p.shape for p in model.parameters()]
    u = _input()
    coarse = baseline.autoencoder.coarse
    with patch.object(coarse, "project_hat", wraps=coarse.project_hat) as solve:
        z = baseline.encode(u)
        assert baseline.latent_divergence(baseline.step_latent(z, 0.005)).abs().max() > 1e-3
        output = baseline(u, 0.005, steps=3)
        solve.assert_not_called()
    _check_gradients(baseline, u, output)


@pytest.mark.parametrize("system", ["hit", "channel"])
def test_sgs_dissipation_and_signed_ablation(system):
    model = PxD3DLatentWorldModel(system, FINE, LATENT, dtype=FP)
    with torch.no_grad():
        model.closure.out.bias.fill_(-10)
        z = model.encode(_input())
        grid = model.autoencoder.coarse
        u = z[:, :3]
        q = grid.fft(u)
        positive, _ = model.closure(z, q, grid, 0.005, True)
        signed, _ = model.closure(z, q, grid, 0.005, False)
        assert all((x >= 0).all() for x in positive)
        assert all((x < 0).all() for x in signed)
        if system == "channel":
            v_volume = torch.nn.functional.pad(grid.dy, (0, 0, 0, 1))
            volume = torch.stack((grid.h, v_volume, grid.h))[:, None]
            work = volume * u * _wall_sgs(grid, u, positive[1])
            assert (work.flatten(1).sum(1) <= 0).all()


def test_hit_low_modes_survive_downsampling_and_prolongation():
    ae = Hit3DLatentAutoencoder(FINE, LATENT, dtype=FP)
    with torch.no_grad():
        ae.lift.weight.zero_()
        u = torch.zeros(1, 3, *FINE, dtype=FP)
        u[:, 2] = torch.sin(torch.arange(16, dtype=FP) * (torch.pi / 8))[:, None, None]
        torch.testing.assert_close(ae(u), u, atol=1e-13, rtol=0)


def test_stretched_grid_preserves_quadratic_wall_profile():
    ae = Channel3DLatentAutoencoder(FINE, LATENT, dtype=FP)
    with torch.no_grad():
        ae.lift.weight.zero_()
        u = ae.fine.poiseuille()[None]
        z = ae.encode(u)
        torch.testing.assert_close(z[0, :3], ae.coarse.poiseuille(), atol=1e-12, rtol=0)
        torch.testing.assert_close(ae.decode(z), u, atol=1e-12, rtol=0)


def test_reject_bad_grid_or_time():
    with pytest.raises(ValueError, match="strides"):
        Hit3DLatentAutoencoder(FINE, (6,) * 3)
    model = PxD3DLatentWorldModel("hit", FINE, LATENT)
    z = model.encode(_input().float())
    with pytest.raises(ValueError, match="step"):
        model.rollout_latent(z, 0.005, steps=0)
    with pytest.raises(ValueError, match="step"):
        model.step_latent(z, float("nan"))
