"""Public v0.3 integration, recorded GPU results and figure source consistency."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import pxd_fluid_world as fw

ROOT = Path(__file__).parents[1]
BENCH = ROOT / "benchmarks"


@pytest.fixture(scope="module")
def report():
    return json.loads((BENCH / "v030_gpu_benchmark.json").read_text(encoding="utf8"))


def test_cylinder_conversion_independent_of_future_observations():
    grid = fw.make_cylinder_domain(20, 12)
    axial = torch.randn(3, 20, 12, dtype=torch.float64) * grid.fluid_mask
    speed = torch.hypot(axial, 0.3 * grid.fluid_mask)
    cells = fw.estimate_cylinder_velocity(speed, axial, grid)
    torch.testing.assert_close(cells[0], fw.estimate_cylinder_velocity(speed[0], axial[0], grid))
    torch.testing.assert_close(axial, cells[:, 0])
    assert cells[:, 1].abs().max() <= 0.301
    assert cells[:, :, ~grid.fluid_mask].count_nonzero() == 0
    with pytest.raises(ValueError):
        fw.estimate_cylinder_velocity(speed[0], axial, grid)
    check = json.loads((BENCH / "v030_cylinder_check.json").read_text())
    comp = check["comparison"]
    assert comp["velocity-magnitude"]["u.npy_rmse"] < 0.001
    assert comp["x-velocity"]["v.npy_rmse"] < 0.001
    assert comp["y-velocity"]["transverse_proxy_rmse"] < 0.1 * comp["y-velocity"]["raw_rms"]


@pytest.mark.parametrize("builder", [fw.make_dam_domain, fw.make_cylinder_domain])
def test_trace_to_xl_rollout_public_api(builder):
    grid = builder(16, 12)
    speed = torch.tensor(1.0, dtype=torch.double, requires_grad=True)
    cond = fw.condition_vector(speed, 1, 0.001, grid)
    cells = torch.zeros(2, 16, 12, dtype=torch.double)
    cells[0, 0] = 0.4
    flux = fw.FluxCalibratedBC()(cells, cond, grid)
    assert grid.divergence(flux).sum().abs() < 1e-12
    model = fw.PxDFluidWorldModelV3(latent_channels=4, modes=2)
    states, pressure = model.rollout(
        fw.collocated_to_mac(cells), cond, grid, 4, 0.01, return_pressure=True
    )
    assert pressure.shape == (4, 16, 12)
    assert grid.divergence(states).abs().max() < 1e-10
    (pressure[-1].square().mean() + states[0][-1].square().mean()).backward()
    assert torch.isfinite(speed.grad) and speed.grad.abs() > 0


def test_full_gpu_partition_and_curriculum(report):
    assert report["mode"] == "gpu" and report["version"] == fw.__version__ == "0.3.0"
    assert report["environment"]["job"] and report["environment"]["threads"] == 8
    assert report["gpu_watch"]["samples"] > 3
    assert not report["gpu_watch"]["other_compute_pids"]
    run = report["cfdbench"]
    assert run["horizon"] == 40 and set(run["examples"]) == {"dam", "cylinder", "cavity", "tube"}
    with (BENCH / "v030_case_audit.csv").open(encoding="utf8") as f:
        audit = {r["case"]: r for r in csv.DictReader(f)}
    records = run["train_cases"] + run["cases"]
    assert len(audit) == len(records) == len({r["case"] for r in records})
    for r in records:
        spec = audit[r["case"]]
        assert (r["split"], r["frames"], r["start"]) == (
            spec["split"],
            int(spec["frames"]),
            int(spec["first_frame"]),
        )
        assert r["solid_cells"] == int(spec["solid_cells"])
        assert r["conditions"][3] == pytest.approx(float(spec["Re"]))
    training = run["training"]
    assert set(training) == {"pxd", "unconstrained", "fno"}
    for model in training.values():
        assert model["curriculum"] == training["pxd"]["curriculum"]
        assert [k for k, n in model["curriculum"]] == [1, 4, 8]
        assert model["updates"] == sum(n for k, n in model["curriculum"]) >= 1500
        assert model["batch_size"] == training["pxd"]["batch_size"]
        assert 350000 <= model["parameters"] <= 500000
        assert model["history"][-1]["update"] == model["updates"]


def test_gpu_aggregates_and_conservation(report):
    data = report["cfdbench"]
    for case in data["cases"]:
        for name, row in case["models"].items():
            assert row["wall_normal_max"] == 0 and row["ms_per_frame"] > 0
            assert len(row["nrmse_curve"]) == len(row["divergence_curve"]) == 40
            for step in (1, 5, 10, 40):
                assert row[f"nrmse_{step}"] == row["nrmse_curve"][step - 1]
            assert row["divergence_max"] == max(row["divergence_curve"])
            if name == "pxd":
                assert row["divergence_max"] < 1e-10
                if case["problem"] == "tube":
                    assert np.all(
                        np.array(row["nrmse_curve"]) + 1e-11 >= case["nrmse_flux_lower_bound"]
                    )
    for summary, group in (("summary", "split"), ("by_problem", "problem")):
        for value, models in data[summary].items():
            for name, metrics in models.items():
                rows = [r["models"][name] for r in data["cases"] if r[group] == value]
                for key, metric in metrics.items():
                    aggregate = max if key.endswith("_max") else np.mean
                    assert metric == pytest.approx(aggregate([r[key] for r in rows]))


def test_gpu_figure_fields(report):
    data = report["cfdbench"]
    for example in data["examples"].values():
        case = next(r for r in data["cases"] if r["case"] == example["case"])
        assert case["split"] == "ood_geo"
        fields = example["fields"]
        mask = np.array(example["fluid"])
        for model, row in case["models"].items():
            diff = np.array(fields[model]) - fields["reference"]
            curl = np.gradient(diff[1], example["lx"] / 64, axis=0) - np.gradient(
                diff[0], example["ly"] / 64, axis=1
            )
            assert np.mean(curl[mask] ** 2) ** 0.5 == pytest.approx(row["vorticity_rmse"])
            assert np.linalg.norm(diff) / np.linalg.norm(fields["reference"]) == pytest.approx(
                row["cartesian_nrmse_curve"][-1]
            )


def test_gpu_pixel_reconstruction_and_scaling(report):
    data = report["tomography"]
    assert data["num_params"] == 4096 and data["noise_std"] == 1e-3
    assert len(set(map(tuple, data["sensors"]))) == 24
    for row in data["cases"].values():
        assert row["iterations"] == row["backward_rollouts"] == row["forward_rollouts"] - 1
        assert len(row["loss_history"]) == len(row["iou_history"]) == row["forward_rollouts"]
        assert row["loss_history"][-1] < row["loss_history"][0]
        true, fit = (np.array(row["fields"][key]) for key in ("true", "estimated"))
        assert true.shape == fit.shape == (4, 64, 64)
        a, b = true[0] < 0.5, fit[0] < 0.5
        assert not any(a[x, y] for x, y in data["sensors"])
        assert (a & b).sum() / (a | b).sum() == pytest.approx(row["iou"])
        assert 2 * (a & b).sum() / (a.sum() + b.sum()) == pytest.approx(row["dice"])
        for key, start in (("", 0), ("wake_", 40)):
            err = (true - fit)[:, start:]
            assert np.mean(err[1:3] ** 2) ** 0.5 == pytest.approx(row[key + "velocity_rmse"])
            assert np.mean(err[3] ** 2) ** 0.5 == pytest.approx(row[key + "vorticity_rmse"])
    rows = report["scaling"]["rows"]
    assert [r["num_params"] for r in rows] == [3, 16, 64, 256, 1024, 4096]
    for r in rows:
        assert r["adjoint_forward"] == r["adjoint_backward"] == 1
        assert r["fd_forward"] == 2 * r["num_params"] + 1 and r["fd_backward"] == 0
        assert r["speedup"] == pytest.approx(r["fd_ms"] / r["adjoint_ms"])
        assert max(r["relative_error"], r["subset_relative_error"]) < 1e-6
        assert min(r["adjoint_peak_bytes"], r["fd_peak_bytes"]) > 0
