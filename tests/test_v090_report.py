"""Recompute release decisions from the recorded L40 trials, including misses."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pxd_fluid_world import __version__

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("sphere", "elbow", "torus", "array")
FINE = (128, 96, 96)


@pytest.fixture(scope="module")
def report():
    return json.loads((ROOT / "benchmarks/v090_gpu_benchmark.json").read_text(encoding="utf8"))


def test_single_l40(report):
    assert report["version"] == __version__ == "0.9.0"
    assert report["complete"] and report["mode"] == "gpu"
    env, watch = report["environment"], report["gpu_watch"]
    assert env["job"] and not env["node"].startswith("login")
    assert env["device"] == "NVIDIA L40" and env["threads"] == 8
    assert env["executable"] == "/public/home/xin.chen/apps/mlip-gpu-env/bin/python"
    assert not watch["other_compute_pids"] and not watch["failed_samples"]
    assert watch["samples"] * watch["interval_s"] >= 0.9 * report["elapsed_s"]
    assert report["state_dtype"] == "float64"


def test_scaling_matrix_and_adjoint(report):
    rows = report["scaling"]
    assert len(rows) == 12
    assert {(tuple(r["shape"]), r["geometry"], r["contrast"]) for r in rows} == {
        (s, g, a)
        for s in [(32,) * 3, (64,) * 3, FINE]
        for g in ("torus", "elbow")
        for a in (1, 100)
    }
    for row in rows:
        jac, mg = row["jacobi"], row["multigrid"]
        assert row["repeats"] == 3 and mg["ms"] > 0 and jac["ms"] > 0
        assert row["speedup"] == pytest.approx(jac["ms"] / mg["ms"])
        assert len(jac["levels"]) == 1 and math.prod(mg["levels"][-1]) <= 512
        for arm in (jac, mg):
            assert arm["iterations"] > 0 and arm["levels"][0] == row["shape"]
            assert arm["passed"] == (arm["divergence"] < 1.0e-11)
    audit = report["gradient"]
    assert set(audit["checks"]) == {"u", "v", "w", "alpha", "boundary_flux"}
    for check in audit["checks"].values():
        expected = abs(check["implicit"] - check["fd"]) / abs(check["fd"])
        assert check["relative_error"] == pytest.approx(expected)
    assert audit["passed"] == all(c["relative_error"] < 1.0e-6 for c in audit["checks"].values())


@pytest.mark.parametrize("name", NAMES)
def test_ood_comparison(report, name):
    cfg, train = report["forecast"], report["training"]
    assert tuple(cfg["shape"]) == FINE and 40 <= cfg["steps"] <= 60
    assert train["pxd"]["parameters"] == train["baseline"]["parameters"] > 0
    tc = train["config"]
    updates = len(tc["horizons"]) * tc["epochs"] * len(tc["seeds"])
    case = report["ood"][name]
    dns = case["dns"]
    for arm in ("pxd", "baseline"):
        assert len(train[arm]["losses"]) == train[arm]["updates"] == updates
        run = case[arm]
        assert run["latent_shape"] == [1, 12, 32, 24, 24] and run["decodes"] == 1
        assert run["replay_max_diff"] < 1.0e-10
        t, latent, field = run["timing"], run["latent"], run["decoded"]
        elapsed = t["encode_s"] + t["rollout_s"] + t["decode_s"]
        assert elapsed == pytest.approx(t["total_s"])
        assert t["speedup"] == pytest.approx(dns["seconds"] / elapsed)
        assert run["speed_pass"] == (t["speedup"] >= 20)
        peak = max(latent["peak_divergence"], field["divergence"])
        assert run["divergence_pass"] == (peak < 1.0e-11)
        if arm == "pxd":
            assert latent["solid_peak_speed"] == latent["blocked_face_peak"] == 0
        assert field["solid_peak_speed"] == field["blocked_face_peak"] == 0
        assert field["energy_relative_error"] == pytest.approx(
            abs(field["kinetic_energy"] / dns["kinetic_energy"] - 1)
        )
        assert len(field["xy_speed"]) == 128 and len(field["xz_vorticity"][0]) == 96
        assert field["wake_start"] == dns["wake_start"]
        assert field["wake_nrmse"] > 0 and field["wake_vorticity_rmse"] > 0
    if name == "sphere":
        drag = case["drag"]
        re = drag["reynolds"]
        assert 20 < re < 260
        cd = 24 / re * (1 + 0.1935 * re**0.6305)
        assert drag["clift_grace_weber"] == pytest.approx(cd)
        assert drag["relative_error"] == pytest.approx(abs(drag["dns"] / cd - 1))
    if name == "torus":
        assert case["bore_flux"]["dns"] > 0


def test_non_twin_iou_and_fd(report):
    row = report["tomography"]
    assert row["shape"] == [32] * 3 and row["fine"] == [64] * 3 and row["unknowns"] == 32768
    mask = np.asarray(row["reference"], dtype=bool)
    pred = np.asarray(row["occupancy"]) >= 0.5
    assert pred.shape == mask.shape == (32, 32, 32)
    assert 0 < len(row["probes"]) == row["probe_count"] < mask.size / 10
    assert row["noise_std"] > 0 and not mask[tuple(np.asarray(row["probes"]).T)].any()
    score = np.count_nonzero(mask & pred) / np.count_nonzero(mask | pred)
    assert row["iou_history"][0] == 0 and len(row["loss"]) == row["iterations"] + 1
    assert row["iou"] == row["iou_history"][-1] == pytest.approx(score)
    assert row["dice"] == pytest.approx(2 * score / (1 + score))
    fd = row["fd"]
    ref = np.asarray(fd["central"])
    assert len(set(fd["indices"])) == len(ref) == 16
    rel = np.linalg.norm(fd["implicit"] - ref) / np.linalg.norm(ref)
    assert fd["relative_error"] == pytest.approx(rel)
    assert fd["passed"] == (rel < 1.0e-6)
