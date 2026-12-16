"""Recompute summaries and geometry scores independently from the GPU archive."""

import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import pxd_fluid_world as fw


@pytest.fixture(scope="module")
def report():
    path = Path(__file__).parents[1] / "benchmarks" / "v050_gpu_benchmark.json"
    return json.loads(path.read_text(encoding="utf8"))


def test_allocation_and_solver_cross_product(report):
    assert report["mode"] == "gpu"
    assert report["version"] == fw.__version__ == "0.5.0"
    env = report["environment"]
    assert env["job"] and env["threads"] == 8 and env["device"] == "NVIDIA L40"
    assert not env["node"].startswith("login")
    assert set(report["runs"]) == {"solver", "matrix", "wake", "noise"}
    watch = report["gpu_watch"]
    assert watch["samples"] >= 5 and watch["other_compute_pids"] == []
    assert watch["failed_samples"] == 0
    section = report["solver"]
    assert section["check_interval"] == 8 and section["replay_check"]["max_abs_delta"] < 1e-10
    assert section["replay_check"]["last_trial_blocks"] > 0
    cases = section["cases"]
    assert {(c["n"], c["shape"], c["alpha"]) for c in cases} == set(
        product([64, 128, 256], ["L", "twins"], ["uniform", "variable"])
    )
    methods = set(product(["Cold", "Warm-1", "XL"], ["jacobi", "multigrid"], [True]))
    methods.update(product(["Cold", "Warm-1", "XL"], ["multigrid"], [False]))
    for case in cases:
        assert case["levels"][-1] == [16, 16]
        rows = {(r["start"], r["preconditioner"], r["cached"]): r for r in case["rows"]}
        assert set(rows) == methods
        for (start, pc, cached), row in rows.items():
            assert row["peak_divergence"] < 1e-11
            assert row["max_field_or_gradient_delta"] < 1e-10
            assert all(
                row[key] > 0
                for key in (
                    "primary_pcg_ms",
                    "adjoint_pcg_ms",
                    "peak_mem_MiB",
                    "refinement_ms",
                    "mg_setup_ms",
                )
            )
            assert len(row["iters"]) == section["steps"]
            assert row["iters"] == rows[start, pc, True]["iters"]
            assert row["mean_iters"] == pytest.approx(np.mean(row["iters"]))
            if pc == "multigrid" and case["alpha"] == "variable":
                assert row["mg_setups"] == (1 if cached else section["steps"])


def _check_stats(totals, rows):
    for key, value in totals.items():
        measured = [r[key] for r in rows]
        assert value["mean"] == pytest.approx(np.mean(measured))
        assert value["std"] == pytest.approx(np.std(measured, ddof=1))


def test_training_and_matrix_controls(report):
    section = report["matrix"]
    assert len(section["cases"]) == 4
    train = {c["mask_sha256"] for c in section["train_cases"]}
    assert len(train) == 36
    assert train.isdisjoint({c["truth"]["mask_sha256"] for c in section["cases"]})
    nets = section["training"]
    assert nets["PxD JM"]["jm_weight"] == nets["No SCF"]["jm_weight"] > 0
    assert nets["PxD MSE"]["jm_weight"] == 0
    for key in ("parameters", "updates", "batch_size", "stages"):
        assert all(m[key] == nets["PxD JM"][key] for m in nets.values())
    methods = {"Fixed-Init", "Fine PDE", "Coarse PDE", "PxD JM", "PxD MSE", "No SCF"}
    for case in section["cases"]:
        assert {r["method"] for r in case["fits"]} == methods
        assert len({r["observation_sha256"] for r in case["fits"]}) == 1
        for fit in case["fits"]:
            cfg = fit["config"]
            assert (
                cfg["substeps"] == cfg["pixel_factor"] == (2 if fit["method"] == "Fine PDE" else 1)
            )
            assert cfg["kappa_max"] == 1e5 and cfg["power"] == 3 and cfg["alpha_min"] == 0.01
            assert len(fit["loss_history"]) == (1 if fit["method"] == "Fixed-Init" else 49)
            assert abs(fit["mu_cosine"]) <= 1.0000001 and fit["mu_norm_ratio"] > 0
    for method in methods:
        rows = [r for c in section["cases"] for r in c["fits"] if r["method"] == method]
        totals = section["summary"][method]
        _check_stats(totals["metrics"], rows)
        time = sum(r["seconds"] for r in rows)
        assert totals["total_seconds"] == pytest.approx(time)
        if method in nets:
            time += nets[method]["seconds"] + section["state_seconds"]
            if nets[method]["jm_weight"]:
                time += section["tangent_seconds"]
        assert totals["amortized_seconds"] == pytest.approx(time / 4)


@pytest.mark.parametrize("key", ["matrix", "wake", "noise"])
def test_inverse_scores_and_observation_support(report, key):
    section = report[key]
    n = section["resolution"]
    m = section["truth_resolution"]
    assert n == 64 and m == (128 if key == "matrix" else 256)
    assert section["fine_dt"] * section["sample_every"] == pytest.approx(section["dt"])
    for case in section["cases"]:
        truth = np.asarray(case["truth"]["mask"], dtype=bool)
        assert truth.shape == (m, m)
        assert case["truth"]["mask_sha256"] == sha256(truth.tobytes()).hexdigest()
        assert not truth[5 * m // 8 :].any()
        assert not any(truth[int(m * x), int(m * y)] for x, y in section["probes"])
        solid = truth.reshape(n, m // n, n, m // n).mean((1, 3)) >= 0.5
        for row in case["fits"]:
            cfg = row["config"]
            assert fw.V5AssimilationConfig(**cfg).horizon_schedule[-1] == row["horizon_history"][-1]
            factor = cfg["pixel_factor"]
            a = np.asarray(row["alpha"])
            chi = (1 - a) / (1 - cfg["alpha_min"])
            rec = (chi >= 0.5).reshape(n, factor, n, factor).mean((1, 3)) >= 0.5
            assert row["iou"] == pytest.approx((solid & rec).sum() / (solid | rec).sum())
            assert row["dice"] == pytest.approx(2 * (solid & rec).sum() / (solid.sum() + rec.sum()))
            assert row["chamfer"] is None if not rec.any() else row["chamfer"] >= 0
            for param, field in (("mu", "mu_error_pct"), ("u_in", "u_error_pct")):
                assert row[field] == pytest.approx(100 * abs(row[param] / case[param] - 1))
            assert row["seconds"] > 0 and np.isfinite(row["loss_history"]).all()
            assert np.isfinite(row["curl"]).all()
            assert row["wake_velocity_rmse"] > 0 and row["wake_vorticity_rmse"] > 0
            if row["method"] != "No SCF":
                assert row["peak_divergence"] < 1e-11


def test_temporal_and_independent_noise_controls(report):
    wake = report["wake"]
    assert wake["steps"] == 50 and all(x >= 0.55 for x, y in wake["probes"])
    fits = wake["cases"][0]["fits"]
    assert {r["method"] for r in fits} == {"upwind", "muscl"}
    assert len({r["observation_sha256"] for r in fits}) == 1
    for r in fits:
        assert r["horizon_history"] == [10] * 8 + [25] * 8 + [50] * 9
        assert r["config"]["optimize_conditions"] and r["config"]["checkpoint_steps"] > 0
    for case in report["noise"]["cases"]:
        assert len(case["fits"]) == 18
        assert len({r["noise_seed"] for r in case["fits"]}) == 9
        for group in case["summary"]:
            static = group["method"] == "projection"
            rows = [r for r in case["fits"] if all(r[k] == group[k] for k in ("method", "sigma"))]
            assert len(rows) == len({r["noise_seed"] for r in rows}) == 3
            assert len({r["observation_sha256"] for r in rows}) == 3
            assert all(r["config"]["projection_only"] == static for r in rows)
            assert all(set(r["horizon_history"]) == {1 if static else 4} for r in rows)
            _check_stats(group["metrics"], rows)


def test_cpu_replay_verifies_field_tangents_and_fitted_wakes(report):
    path = Path(__file__).parents[1] / "benchmarks" / "v050_probe_audit.json"
    replay = json.loads(path.read_text(encoding="utf8"))
    assert replay["job"] == report["environment"]["job"] and replay["device"] == "cpu"
    expected = {
        (case["name"], fit["method"]) for case in report["matrix"]["cases"] for fit in case["fits"]
    }
    assert {(r["case"], r["method"]) for r in replay["rows"]} == expected
    for row in replay["rows"]:
        assert row["field_cosine_delta"] < 1e-4 and row["field_ratio_delta"] < 1e-4
        assert row["velocity_rmse_delta"] < 1e-6 and row["vorticity_rmse_delta"] < 1e-5
        assert -1 <= row["probe_cosine"] <= 1 and row["probe_norm_ratio"] > 0
        assert row["sharp_probe_tangent_rms"] > 0
