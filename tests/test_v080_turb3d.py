"""v0.8 training objectives, matched latent models and independent L40 audit."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

import pxd_fluid_world as fw
from pxd_fluid_world.turb3d.dns_channel3d import ChannelDNS, mkm_reference
from pxd_fluid_world.turb3d.dns_hit3d import CBC_ENERGY, HIT3D
from pxd_fluid_world.turb3d.latent_world_3d import (
    PxD3DLatentWorldModel,
    Unconstrained3DLatentBaseline,
)
from pxd_fluid_world.turb3d.losses import physics_losses
from pxd_fluid_world.turb3d.sgs import MultibandSGS

ROOT = Path(__file__).resolve().parents[1]
FP = torch.float64


def test_stationary_forcing_changes_only_the_power_in_the_low_band():
    dns = HIT3D(16, forcing=0)
    q = dns.fft(HIT3D(16).initialize(2))
    free = dns.step_hat(q, 0.003)
    forced = dns.thermostat(free, 1.9)
    torch.testing.assert_close(forced[:, dns.k2 > 4], free[:, dns.k2 > 4], atol=0, rtol=0)
    torch.testing.assert_close(forced[:, 0, 0, 0], free[:, 0, 0, 0], atol=0, rtol=0)
    assert dns.kinetic_energy(dns.ifft(forced)).item() == pytest.approx(1.9, abs=1e-12)
    assert dns.divergence(dns.ifft(forced)).abs().max() < 1e-12


def test_cbc_conditioning_preserves_resolved_shell_integrals():
    dns = HIT3D(32, forcing=0)
    q = dns.cbc_initial_hat(7, 6.0)
    e = dns._spectrum_hat(q)
    assert e.sum() == pytest.approx(CBC_ENERGY[42])
    assert e[0] == 0 and e[16:].count_nonzero() == 0
    q2 = dns.cbc_initial_hat(7, 2.0)
    torch.testing.assert_close(dns._spectrum_hat(q2), e)
    assert (q - q2).abs().max() > 1e-4
    developed = dns.match_shells(dns.step_hat(q, 0.002), e)
    torch.testing.assert_close(dns._spectrum_hat(developed), e)
    assert (developed - q).abs().max() > 1e-5
    assert dns.divergence(dns.ifft(developed)).abs().max() < 1e-12


def test_hit_backscatter_and_dissipative_cutoff_are_distinct():
    grid = HIT3D(32, forcing=1.9)
    closure = MultibandSGS(24, grid, "cpu")
    q = grid.fft(grid.initialize()[None])
    # Drive one transfer head positive and the dissipation head negative.
    heads = torch.tensor([[20, 20, 20, -10, -10, -10]], dtype=FP)
    rates, k = closure.hit_rates(grid, q, heads, True)
    signed, _ = closure.hit_rates(grid, q, heads, False)
    assert k.item() == pytest.approx(1.5)
    band = (grid._shell >= 4) & (grid._shell <= 12)
    assert (rates[0, 0, band] < 0).any()
    assert (rates[0, 0, ~band] >= 0).all()
    assert (signed[0, 0, grid._shell > 12] < 0).all()


def test_wall_feedback_has_zero_bulk_source_and_resolves_sublayer():
    grid = ChannelDNS(32, 48, 32)
    assert (1 + grid.y[0]) / grid.nu < 1.5
    closure = MultibandSGS(24, grid, "cpu")
    x = grid.turbulent()
    closure.fit_moments([x], grid, 0.006)
    z = torch.zeros(1, 24, *grid.shape, dtype=FP)
    z[:, :3] = x * 0.92
    visc, _, stress = closure(z, grid.fft(z[:, :3]), grid, 0.006, True)
    assert all((v >= 0).all() for v in visc)
    assert not torch.allclose(*visc)
    assert stress.abs().max() > 0
    assert abs((stress[:, 0].mean((1, 3)) @ grid.h).item()) < 1e-11


def test_log_shell_weighting_and_parseval_losses():
    dns = HIT3D(32)
    x = torch.arange(dns.n, dtype=FP) * (2 * torch.pi / dns.n)
    target = torch.zeros(1, 3, *dns.shape, dtype=FP)
    target[:, 1] = (2 * x).sin()[:, None, None]
    target[:, 2] = (4 * x).sin()[:, None, None]
    assert all(v == 0 for v in physics_losses(target, target, dns).values())
    # Only shell 4 changes. K = (1+1)/4 → (1+4)/4, Ω = (4+16)/4 → (4+64)/4.
    pred = target.clone()
    pred[:, 2] *= 2
    losses = physics_losses(pred.requires_grad_(), target, dns)
    expected = {
        "velocity": 0.5,
        "log_spectrum": 2 * np.log(4) ** 2 / (15 + 7),
        "energy": 1.5**2,
        "enstrophy": 2.4**2,
        "tail": 0,
    }
    assert {k: v.item() for k, v in losses.items()} == pytest.approx(expected)
    sum(losses.values()).backward()
    assert pred.grad.isfinite().all() and pred.grad.abs().max() > 0


def test_wall_gradient_and_profile_losses():
    dns = ChannelDNS(16, 16, 16)
    target = dns.turbulent()[None]
    pred = target.clone()
    pred[:, 0, :, 0, :] += 0.05
    losses = physics_losses(pred.requires_grad_(), target, dns)
    # A uniform offset on the bottom plane changes just one wall gradient.
    mean = target[0, 0].mean((0, 2))
    shear = torch.stack((mean, mean.flip(0))) @ dns.wall_gradient
    expected = (0.05 * dns.wall_gradient[0]).square() / shear.square().sum()
    torch.testing.assert_close(losses["wall_shear"], expected)
    assert losses["mean_profile"] > 0
    assert losses["reynolds"] < 1e-20 and losses["horizontal_spectrum"] < 1e-20
    losses["wall_shear"].backward()
    assert pred.grad[:, 0, :, 0, :].abs().max() > 0
    assert pred.grad[:, 0, :, 2:-2, :].count_nonzero() == 0
    # Scaling velocities scales each RMS linearly and the covariance quadratically.
    scaled = physics_losses(1.1 * target, target, dns)
    assert scaled["reynolds"].item() == pytest.approx((3 * 0.1**2 + 0.21**2) / 4)
    for name in ("wall_shear", "mean_profile", "horizontal_spectrum"):
        assert scaled[name].item() == pytest.approx(0.01)


@pytest.mark.parametrize("system", ["hit", "channel"])
def test_matched_24_channel_rollout_with_physics_gradients(system):
    kwargs = dict(shape=(16,) * 3, latent_shape=(8,) * 3, channels=24, dtype=FP)
    pxd = PxD3DLatentWorldModel(system, **kwargs)
    baseline = Unconstrained3DLatentBaseline(system, **kwargs)
    baseline.load_state_dict(pxd.state_dict(), strict=True)
    assert sum(p.numel() for p in pxd.parameters()) == sum(p.numel() for p in baseline.parameters())
    dns = pxd.autoencoder.fine
    target = (dns.initialize() if system == "hit" else dns.turbulent())[None]
    for model in (pxd, baseline):
        u = target.clone().requires_grad_()
        z = model.encode(u)
        assert z.shape == (1, 24, 8, 8, 8)
        ae = model.autoencoder
        with patch.object(ae, "decode", wraps=ae.decode) as decode:
            end = model.rollout_latent(z, dt=0.005, steps=4)
            decode.assert_not_called()
            divergence = model.latent_divergence(end).abs().max()
            assert divergence < 1e-11 if model is pxd else divergence > 1e-11
            field = model.decode(end)
            decode.assert_called_once()
        assert dns.divergence(field).abs().max() < 1e-11
        sum(physics_losses(field, target, dns).values()).backward()
        assert u.grad.isfinite().all() and u.grad.abs().max() > 0
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        assert all(g is not None and g.isfinite().all() for g in grads)
        assert any(g.abs().max() > 0 for g in grads)


@pytest.fixture(scope="module")
def report():
    return json.loads((ROOT / "benchmarks/v080_gpu_benchmark.json").read_text(encoding="utf8"))


def test_exclusive_l40_run(report):
    assert report["version"] == fw.__version__ == "0.8.0"
    assert report["mode"] == "gpu" and report["state_dtype"] == "float64"
    env, watch = report["environment"], report["gpu_watch"]
    assert env["job"] and not env["node"].startswith("login")
    assert env["device"] == "NVIDIA L40" and env["threads"] == 8
    assert env["executable"] == "/public/home/xin.chen/apps/mlip-gpu-env/bin/python"
    assert not watch["other_compute_pids"] and watch["failed_samples"] == 0
    assert watch["samples"] * watch["interval_s"] >= 0.9 * report["elapsed_s"]


@pytest.mark.parametrize("case", ["forced", "cbc", "channel"])
def test_matched_l40_training_and_rollout(report, case):
    run = report[case]
    cfg = run["config"]
    assert cfg["shape"] == ([128, 96, 128] if case == "channel" else [128] * 3)
    assert cfg["latent_shape"] == [24, 32, 48 if case == "channel" else 32, 32]
    assert cfg["curriculum"] == [1, 4, 8, 16, 32]
    assert 100 <= cfg["steps"] <= 200 and cfg["stride"] >= 8
    assert cfg["outputs"] == sorted(set(cfg["outputs"]))
    assert 16 <= len(cfg["outputs"]) <= 20 and cfg["outputs"][-1] == cfg["steps"]
    if case == "channel":
        assert cfg["train_steps"] * cfg["stride"] >= 2400 and run["gates"][-1]["passed"]
    a, b = (run[arm]["training"] for arm in ("pxd", "baseline"))
    assert a["initial_sha256"] == b["initial_sha256"]
    assert a["updates"] == cfg["updates_per_stage"] * len(cfg["curriculum"])
    assert 600 <= a["updates"] == b["updates"] <= 1200
    assert 60_000 <= a["parameters"] == b["parameters"] <= 250_000
    for arm in ("pxd", "baseline"):
        r = run[arm]
        fit = r["training"]
        assert len(fit["loss"]) == fit["updates"] and np.isfinite(fit["loss"]).all()
        assert fit["seconds"] > 0 and r["decodes"] == len(cfg["outputs"])
        assert min(r["encode_s"], r["rollout_s"], r["decode_s"]) > 0
        assert r["seconds"] == pytest.approx(r["encode_s"] + r["rollout_s"] + r["decode_s"])
        assert r["speedup"] == pytest.approx(run["dns"]["seconds"] / r["seconds"])
        trace = r["latent_linf"]
        assert len(trace) == cfg["steps"] + 1
        if r["stable"]:
            assert np.isfinite(trace).all() and max(trace) < 100 * trace[0]
            assert r["peak_divergence"] == max(r["physical_divergence"], r["latent_divergence"])
        else:
            assert 0 < r["failure_step"] <= cfg["steps"]


def _wall_error(pred, ref):
    u = np.interp(ref["y_plus"], [0, *pred["y_plus"]], [0, *pred["u_plus"]])
    return np.sqrt(np.sum((u - ref["u_plus"]) ** 2) / np.sum(np.square(ref["u_plus"])))


def _slope(record):
    k = np.arange(4, 11)
    alpha = -np.polyfit(np.log(k), np.log(record["spectrum"][4:11]), 1)[0]
    assert record["alpha"] == pytest.approx(alpha)
    return alpha


def test_l40_dns_provenance_and_reference_calibration(report):
    hit, cbc, wall = (report[key] for key in ("forced", "cbc", "channel"))
    assert hit["config"]["spinup_steps"] > 1280
    assert hit["config"]["fit_shells"] == [4, 10]
    drift = max(abs(k / hit["initial"]["energy"] - 1) for k in hit["dns"]["energy"])
    assert drift == pytest.approx(hit["selected"]["max_drift"], abs=1e-15)
    assert drift < 0.04
    assert 1.67 <= hit["dns"]["alpha"] <= 1.78
    assert hit["selected"] in hit["calibration"]
    assert hit["selected"]["alpha"] == pytest.approx(_slope(hit["dns"]))
    assert sum(hit["dns"]["spectrum"]) == pytest.approx(np.mean(hit["dns"]["energy"]))
    assert cbc["initial"]["energy"] == pytest.approx(CBC_ENERGY[42])
    assert cbc["config"]["train_seed"] != cbc["config"]["seed"]
    errors = []
    for station in (98, 171):
        reference = cbc["dns"]["stations"][str(station)]
        assert sum(reference["spectrum"]) == pytest.approx(reference["energy"])
        assert cbc["experiment"]["stations"][str(station)]["energy"] == CBC_ENERGY[station]
        errors.append(reference["energy"] / CBC_ENERGY[station] - 1)
    selected = next(
        t
        for t in cbc["calibration"]
        if all(t[k] == cbc["config"][k] for k in ("radial_power", "seed", "spinup_steps"))
    )
    assert selected["signed_errors"] == pytest.approx(errors)
    assert cbc["reference_passed"] and max(map(abs, errors)) < 0.06
    profile = wall["training_statistics"]
    assert _wall_error(profile, wall["mkm"]) <= 0.05
    assert abs(profile["re_tau"] / 180 - 1) <= 0.05
    assert 11 <= profile["peak_y_plus"] <= 20
    for field, threshold in (("u_rms", 2), ("v_rms", 0.5), ("w_rms", 0.6), ("minus_uv", 0.5)):
        assert max(profile[field]) > threshold


@pytest.mark.parametrize("arm", ["pxd", "baseline"])
def test_eight_unchanged_criteria(report, arm):
    forced, cbc, channel = (report[key] for key in ("forced", "cbc", "channel"))
    a = _slope(forced[arm]) if forced[arm]["stable"] else None
    p = channel[arm].get("statistics")
    refs = (channel["dns"]["statistics"], mkm_reference())
    assert channel["mkm"] == refs[1]
    if p:
        assert p["cf"] == pytest.approx(2 * (p["u_tau"] / p["bulk"]) ** 2)
        assert p["re_tau"] == pytest.approx(p["u_tau"] / channel["config"]["nu"])
        assert p["peak_u_rms"] == max(p["u_rms"])
        assert p["peak_y_plus"] == p["y_plus"][np.argmax(p["u_rms"])]

    def station_energy(source, station):
        k = cbc["config"]["outputs"].index(station - 42)
        energy = cbc[source]["energy"][k]
        assert cbc[source]["stations"][str(station)]["energy"] == pytest.approx(energy)
        return energy

    def speed(case):
        return case["dns"]["seconds"] / case[arm]["seconds"]

    expected = {
        "slope": a is not None
        and abs(a - _slope(forced["dns"])) <= 0.15
        and abs(a - 5 / 3) <= 0.20,
        "decay": cbc[arm]["stable"]
        and all(
            abs(station_energy(arm, i) / ref - 1) <= 0.08
            for i in (98, 171)
            for ref in (CBC_ENERGY[i], station_energy("dns", i))
        ),
        "stability": all(
            run[arm]["stable"]
            and max(run[arm]["latent_divergence"], run[arm]["physical_divergence"]) < 1e-11
            for run in (forced, cbc)
        ),
        "hit_speed": min(speed(forced), speed(cbc)) >= 25,
        "wall_law": p and all(_wall_error(p, ref) <= 0.05 for ref in refs),
        "friction": p
        and abs(p["re_tau"] / 180 - 1) <= 0.05
        and all(abs(p[key] / ref[key] - 1) <= 0.05 for key in ("cf", "re_tau") for ref in refs),
        "peak": p
        and 11 <= p["peak_y_plus"] <= 20
        and all(abs(p["peak_u_rms"] / ref["peak_u_rms"] - 1) <= 0.12 for ref in refs),
        "channel_speed": speed(channel) >= 20,
    }
    card = report["scorecard" if arm == "pxd" else "baseline_scorecard"]
    assert {k: v["status"] for k, v in card.items()} == {
        k: "PASS" if passed else "FAIL" for k, passed in expected.items()
    }
