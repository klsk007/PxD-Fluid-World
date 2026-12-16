"""Verify the GPU report, acquisition geometry, saved reconstructions and replay."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import pxd_fluid_world as fw

BENCH = Path(__file__).parents[1] / "benchmarks"


@pytest.fixture(scope="module")
def report():
    return json.loads((BENCH / "v040_gpu_benchmark.json").read_text(encoding="utf8"))


def test_single_gpu_and_nontwin_acquisitions(report):
    assert report["mode"] == "gpu" and report["version"] == fw.__version__ == "0.4.0"
    assert report["environment"]["job"] and report["environment"]["threads"] == 8
    watch = report["gpu_watch"]
    assert watch["samples"] >= 4 and watch["failed_samples"] == 0
    assert watch["other_compute_pids"] == []
    for name, ratio, probes in (("tomography", 4, 24), ("vortex", 2, 16), ("comparison", 2, 24)):
        section = report[name]
        n = section["resolution"]
        assert n == 64 and section["truth_resolution"] == ratio * n
        assert section["channels"] == ["u", "v"]
        assert section["sample_every"] == ratio
        assert section["dt"] == pytest.approx(ratio * section["fine_dt"])
        assert len(set(map(tuple, section["probes"]))) == probes
        for case in section["cases"]:
            mask = np.array(case["truth"]["mask"], dtype=bool)
            assert mask.shape == (ratio * n, ratio * n)
            assert sha256(mask.tobytes()).hexdigest() == case["truth"]["mask_sha256"]
            assert mask.any() and not mask[5 * len(mask) // 8 :].any()
            assert not any(
                mask[int(x * len(mask)), int(y * len(mask))] for x, y in section["probes"]
            )
            solid = mask.reshape(n, ratio, n, ratio).mean((1, 3)) >= 0.5
            for fit in case["fits"]:
                cfg = fit["config"]
                assert fit["seconds"] > 0
                assert fit["horizon_history"][-1] == section["steps"]
                assert len(fit["loss_history"]) == sum(cfg["iterations"]) + 1
                assert len(fit["horizon_history"]) == len(fit["loss_history"])
                assert np.isfinite(fit["loss_history"]).all()
                assert np.shape(fit["curl"]) == (len(section["snapshots"]), n, n)
                f = cfg["pixel_factor"]
                alpha = np.asarray(fit["alpha"])
                assert alpha.shape == (n * f, n * f)
                fitted = (alpha < 0.5).reshape(n, f, n, f).mean((1, 3)) >= 0.5
                intersection = (solid & fitted).sum()
                assert fit["iou"] == pytest.approx(intersection / (solid | fitted).sum())
                assert fit["dice"] == pytest.approx(2 * intersection / (solid.sum() + fitted.sum()))
                for param, field in (("mu", "mu_error_pct"), ("u_in", "u_error_pct")):
                    assert fit[field] == pytest.approx(100 * abs(fit[param] / case[param] - 1))
                if fit["method"] != "No SCF":
                    assert fit["peak_divergence"] < 1e-10


def test_noise_sweep_and_far_only_continuation(report):
    tomo = report["tomography"]
    assert tomo["num_params"] == 4096
    assert {c["name"] for c in tomo["cases"]} == {"L", "twins"}
    for case in tomo["cases"]:
        assert sorted(f["sigma"] for f in case["fits"]) == [0.001, 0.005, 0.01]
        for fit in case["fits"]:
            assert fit["config"]["initial_blob"] is None
            assert fit["config"]["upstream_limit"] is None
            assert not fit["config"]["optimize_conditions"]
            assert fit["chamfer"] >= 0
    wake = report["vortex"]
    assert wake["steps"] == 50 and 150 < wake["diameter_re"] < 200
    assert all(0.55 <= x <= 0.9 for x, _ in wake["probes"])
    (case,) = wake["cases"]
    assert not np.array(case["truth"]["mask"])[64:].any()
    assert len(case["fits"]) == 4
    for kind in ("pixels", "disk"):
        fits = {f["method"]: f for f in case["fits"] if f["parameterization"] == kind}
        assert set(fits["single"]["horizon_history"]) == {50}
        assert set(fits["progressive"]["horizon_history"]) == {10, 25, 50}
        assert len(fits["progressive"]["loss_history"]) == len(fits["single"]["loss_history"])
        for fit in fits.values():
            assert fit["sigma"] == 0.002
            assert fit["config"]["optimize_conditions"] and fit["config"]["checkpoint_steps"] > 0


def test_training_split_and_matched_comparisons(report):
    run = report["comparison"]
    train = run["train_cases"]
    assert {c["family"] for c in train} == {"ellipse", "bar", "L", "twins"}
    train_masks = {c["mask_sha256"] for c in train}
    test_masks = {c["truth"]["mask_sha256"] for c in run["cases"]}
    assert len(train_masks) == len(train) >= 36
    assert len(test_masks) == len(run["cases"]) == 4 and train_masks.isdisjoint(test_masks)
    pxd, baseline = (run["training"][k] for k in ("PxD", "No SCF"))
    for k in ("parameters", "stages", "updates", "batch_size"):
        assert pxd[k] == baseline[k]
    for case in run["cases"]:
        rows = {f["method"]: f for f in case["fits"]}
        assert set(rows) == {"PDE", "PxD", "No SCF"}
        assert len({len(r["loss_history"]) for r in rows.values()}) == 1
        for method, fit in rows.items():
            assert fit["config"]["pixel_factor"] == (2 if method == "PDE" else 1)
            assert fit["speedup"] == pytest.approx(rows["PDE"]["seconds"] / fit["seconds"])


def test_strict_wake_replay(report):
    audit = json.loads((BENCH / "v040_wake_audit.json").read_text(encoding="utf8"))
    assert audit["job"] == report["environment"]["job"]
    for name in report["runs"]:
        fits = [(c["name"], f) for c in report[name]["cases"] for f in c["fits"]]
        assert len(fits) == len(audit[name])
        for (case, fit), row in zip(fits, audit[name]):
            assert case == row["case"]
            assert all(fit[k] == row[k] for k in ("method", "parameterization", "sigma"))
            for field in ("velocity", "vorticity"):
                assert row[f"{field}_rmse_at_0625"] > 0
                # The mixed-precision neural replay runs on CPU with rounded alpha.
                # Check relative agreement since curl and velocity use different units.
                assert row[f"{field}_abs_difference_at_055"] < 1e-4 * fit[f"wake_{field}_rmse"]
