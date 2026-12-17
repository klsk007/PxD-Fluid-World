"""Recompute timing, acceptance, crossing and gradient metrics from L40 traces."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import pxd_fluid_world as fw


@pytest.fixture(scope="module")
def report():
    path = Path(__file__).parents[1] / "benchmarks/v060_gpu_benchmark.json"
    return json.loads(path.read_text(encoding="utf8"))


def test_single_allocation_and_complete_sweep(report):
    assert report["version"] == fw.__version__ == "0.6.0"
    assert report["mode"] == "gpu"
    env = report["environment"]
    assert env["job"] and env["device"] == "NVIDIA L40" and env["threads"] == 8
    assert not env["node"].startswith("login")
    watch = report["gpu_watch"]
    assert (
        watch["samples"] >= 27 and watch["failed_samples"] == 0 and not watch["other_compute_pids"]
    )
    cases = report["exp1"]
    assert len(cases) == 24
    assert {(c["nx"], c["re"], c["cfl"]) for c in cases} == set(
        product((128, 256), (50, 100, 150), (1, 3, 5, 10))
    )
    for c in cases:
        assert c["nx"] == 2 * c["ny"]
        assert set(c["methods"]) == {"prev", "linear", "xl", "insitu_ml", "oracle"}
        assert max(c["methods"]["oracle"]["outer"]) == 0
        assert c["levels"][0] == [c["nx"], c["ny"]]
        assert np.prod(c["levels"][-1]) <= 256
        signal = np.array(c["probe"])
        assert signal.std() > 1e-4
        cross = np.flatnonzero((signal[:-1] < signal.mean()) & (signal[1:] >= signal.mean()))
        times = cross + (signal.mean() - signal[cross]) / np.diff(signal)[cross]
        assert len(times) >= 2
        assert c["period_steps"] == pytest.approx(np.diff(times).mean())
        assert c["strouhal"] == pytest.approx(c["d"] / (c["dt"] * c["period_steps"]))
        assert c["cfl"] == pytest.approx(c["dt"] * c["spin_peak"])


def _rate(flags):
    proposals = [flag for flag in flags if flag is not None]
    return 100 * np.mean(proposals) if proposals else None


def test_cylinder_accuracy_overheads_and_break_even(report):
    for case in [*report["exp1"], report["exp2"]]:
        base = case["methods"]["prev"]
        n = len(case["inflow"])
        assert n >= 120
        for key, row in case["methods"].items():
            assert len(row["outer"]) == len(row["pcg"]) == len(row["wall_ms"]) == n
            assert row["max_div"] < 1e-11 and row["max_mom"] <= report["implicit"]["mom_tol"]
            assert row["max_du"] < 1e-6 and row["max_dp"] < 1e-5
            assert row["outer_mean"] == pytest.approx(np.mean(row["outer"]))
            assert row["outer_reduction_pct"] == pytest.approx(
                100 * (1 - sum(row["outer"]) / sum(base["outer"]))
            )
            assert row["classical_speedup"] == pytest.approx(
                sum(base["solver_ms"]) / sum(row["solver_ms"])
            )
            assert row["effective_speedup"] == pytest.approx(
                sum(base["wall_ms"]) / sum(row["wall_ms"])
            )
            overhead = sum(np.array(row[k]) for k in ("infer_ms", "train_ms", "safeguard_ms"))
            assert np.all(row["solver_ms"] + overhead <= np.array(row["wall_ms"]) + 1e-6)
            if key in ("insitu_ml", "frozen"):
                assert row["acceptance_pct"] == pytest.approx(_rate(row["accepted"]))
                assert 0 < row["parameters"] < 15000
                assert row["updates"] == sum(loss is not None for loss in row["loss"])
                assert sum(row["safeguard_ms"]) > 0
            saved = np.cumsum(base["wall_ms"]) - np.cumsum(row["wall_ms"])
            good = np.flatnonzero(np.minimum.accumulate(saved[::-1])[::-1] > 0)
            step = int(good[0]) + 1 if len(good) else None
            assert step == row["amortization_steps"]
            if step and case["period_steps"]:
                assert row["amortization_cycles"] == pytest.approx(step / case["period_steps"])
            else:
                assert row["amortization_cycles"] is None


def test_regime_shift_and_freeze(report):
    case = report["exp2"]
    assert (case["nx"], case["ny"]) == (128, 64)
    start, end = case["shift"]
    rows = case["methods"]
    assert set(rows) == {"prev", "xl", "frozen", "insitu_ml"}
    assert max(case["inflow"]) * case["re"] > 130
    assert all(loss is None for loss in rows["frozen"]["loss"][start:])
    assert all(loss is not None for loss in rows["insitu_ml"]["loss"][start:])
    for name, i, j in [("before", 0, start), ("during", start, end), ("after", end, None)]:
        for key in ("frozen", "insitu_ml"):
            row = rows[key]
            phase = row["phases"][name]
            assert phase["outer_mean"] == pytest.approx(np.mean(row["outer"][i:j]))
            assert phase["acceptance_pct"] == pytest.approx(_rate(row["accepted"][i:j]))
            assert phase["effective_speedup"] == pytest.approx(
                sum(rows["prev"]["wall_ms"][i:j]) / sum(row["wall_ms"][i:j])
            )
    curl = case["vorticity"]
    np.testing.assert_allclose(
        np.array(curl["prev"], float), np.array(curl["insitu_ml"], float), rtol=0, atol=1e-6
    )


def test_dual_gradient_and_time_accounting(report):
    part = report["exp3"]
    assert part["trials"] == 40 and {c["n"] for c in part["cases"]} == {64, 128}
    for case in part["cases"]:
        rows = case["methods"]
        assert set(rows) == {"cold", "prev", "xl", "dual"}
        baseline = rows["cold"]
        ref = np.asarray(baseline["gradients"])
        assert ref.shape == (40, 5)
        for row in rows.values():
            rel = np.linalg.norm(row["gradients"] - ref, axis=1) / np.linalg.norm(ref, axis=1)
            assert max(rel) < 1e-8
            np.testing.assert_allclose(rel, row["gradient_rel_error"], atol=1e-17)
            for side in ("forward", "adjoint"):
                key = side + "_iters"
                assert len(row[key]) == 40
                assert row[side + "_reduction_pct"] == pytest.approx(
                    100 * (1 - sum(row[key]) / sum(baseline[key]))
                )
            assert row["wall_ms"] == pytest.approx(sum(row["total_ms"]))
            assert row["solver_ms"] == pytest.approx(
                sum(sum(row[k]) for k in ("forward_ms", "adjoint_ms", "setup_ms"))
            )
            for kind, key in (("classical", "solver_ms"), ("effective", "wall_ms")):
                assert row[kind + "_speedup"] == pytest.approx(baseline[key] / row[key])
        assert case["fastest"] == min(rows, key=lambda k: rows[k]["wall_ms"])
