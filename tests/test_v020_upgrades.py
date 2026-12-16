"""Public v0.2 integration and CFDBench schema checks, runnable without downloads."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pxd_fluid_world import (
    CFDBenchDataset,
    FNO2dFluidBaseline,
    PxDFluidWorldModelV2,
    XLSCFState,
    collocated_to_mac,
    make_tube_domain,
)

# Metadata as distributed in the two real archives. If no data are installed,
# exercise the same native schemas and axes with asymmetric sentinel arrays.
CASES = [
    (
        "tube/geo/case0172",
        dict(
            height=0.5, width=2.5, vel_in=1, density=100, viscosity=0.1, dx=0.0390625, dy=0.0078125
        ),
    ),
    ("tube/prop/case0050", dict(height=0.1, width=1, vel_in=1, density=0, viscosity=0.01)),
    (
        "cavity/geo/case0021",
        dict(height=0.02, width=0.05, vel_top=1, density=100, viscosity=0.1, rotated=True),
    ),
    (
        "cavity/bc/case0000",
        dict(height=0.01, width=0.01, vel_top=1, density=1, viscosity=1e-5, rotated=False),
    ),
]


@pytest.mark.parametrize("name,params", CASES)
def test_real_archive_schema_and_axes(tmp_path, name, params):
    root = Path(__file__).parents[1] / "data/cfdbench"
    if not (root / name / "case.json").exists():
        root = tmp_path
        case = root / name
        case.mkdir(parents=True)
        (case / "case.json").write_text(json.dumps(params), encoding="utf8")
        u = np.arange(3 * 64 * 64, dtype=np.float64).reshape(3, 64, 64)
        np.save(case / "u.npy", u)
        np.save(case / "v.npy", -u)
    problem, subset, case_id = name.split("/")
    data = CFDBenchDataset(root, problem, subset, frames=2, dtype=torch.float64)
    index = next(i for i, case in enumerate(data.cases) if case.path.name == case_id)
    assert data.cases[index].parameters == params
    x, y, cond, fluid, meta = data[index]
    for field, key in zip((x, y), "uv"):
        raw = np.load(root / name / f"{key}.npy", mmap_mode="r")
        assert raw.shape[1:] == (64, 64) and raw.dtype == np.float64
        assert meta["frames"] == len(raw)
        np.testing.assert_array_equal(field.numpy(), raw[:2].transpose(0, 2, 1))
    assert fluid.all()
    assert meta["boundary"] == ("moving_lid" if problem == "cavity" else "inlet_outlet")
    assert meta["rotated"] == params.get("rotated", False)
    assert meta["dt"] == 0.1 and meta["dx"] == params["width"] / 64
    assert meta["valid_conditions"] == (params["density"] > 0)
    speed = params.get("vel_top", params.get("vel_in"))
    re = speed * params["density"] * params["height"] / params["viscosity"]
    assert cond.tolist() == pytest.approx(
        [speed, params["density"], params["viscosity"], re, params["width"], params["height"]]
    )


def test_native_tube_two_step_public_api():
    torch.manual_seed(17)
    grid = make_tube_domain(64, 64, lx=1, ly=0.1, u_in=0.2)
    cond = torch.tensor([0.2, 100, 0.1, 20, 1, 0.1], dtype=torch.float64)
    u0 = collocated_to_mac(torch.randn(2, 64, 64, dtype=torch.float64) * 0.01)
    model = PxDFluidWorldModelV2(channels=4)
    h = XLSCFState()
    state = model.step(u0, cond, grid, 0.1, xl_state=h)
    assert h.step_predict().shape == (64, 64)
    out = model.step(state, cond, grid, 0.1, xl_state=h)
    assert grid.divergence(out).abs().max() < 1e-10
    assert out[1][:, [0, -1]].count_nonzero() == 0
    out[0].square().mean().backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())
    fno = FNO2dFluidBaseline(channels=4)
    v = fno(u0, cond, grid, 0.1)
    assert v[0].shape == out[0].shape
    v[1].square().mean().backward()
    assert all(p.grad.isfinite().all() for p in fno.parameters())


def test_measured_gpu_report_consistency():
    """Check the saved case partition, raw iteration samples and reported metrics."""
    report = json.loads(
        (Path(__file__).parents[1] / "benchmarks/v020_gpu_benchmark.json").read_text(
            encoding="utf8"
        )
    )
    assert report["mode"] == "gpu"
    for size in ("64", "128"):
        result = report["solver"][size]
        assert result["steps"] == 50
        cold = result["methods"]["cold"]
        for method in result["methods"].values():
            assert len(method["ms"]) == len(method["iterations"]) == 50
            assert np.mean(method["ms"]) == pytest.approx(method["mean_ms"])
            assert np.mean(method["iterations"]) == pytest.approx(method["mean_iters"])
            assert method["speedup_vs_cold"] == pytest.approx(cold["mean_ms"] / method["mean_ms"])
    data = report["cfdbench"]
    assert data["horizon"] == 40
    assert (
        len({(m["updates"], m["unroll"], m["batch_size"]) for m in data["training"].values()}) == 1
    )
    train, test = data["train_cases"], data["cases"]
    assert {r["case"] for r in train}.isdisjoint(r["case"] for r in test)
    for problem in ("tube", "cavity"):
        seen = [r["conditions"] for r in train if r["case"].startswith(problem + "/")]
        held = [r for r in test if r["case"].startswith(problem + "/")]
        assert {r["split"] for r in held} == {"id", "ood_prop", "ood_geo"}
        for row in held:
            assert row["frames"] == data["horizon"] + 1
            if row["split"] == "ood_prop":
                assert row["conditions"][3] > max(c[3] for c in seen)
            if row["split"] == "ood_geo":
                assert row["conditions"][4:] not in [c[4:] for c in seen]
            for model in row["models"].values():
                assert len(model["nrmse_curve"]) == data["horizon"]
                assert model["nrmse_curve"][-1] == model["nrmse_final"]
                assert model["wall_normal_max"] == 0
    for split, models in data["summary"].items():
        for name, metrics in models.items():
            for metric, value in metrics.items():
                samples = [r["models"][name][metric] for r in test if r["split"] == split]
                aggregate = max if metric.endswith("_max") else np.mean
                assert aggregate(samples) == pytest.approx(value)
    inverse = report["inverse"]
    assert inverse["resolution"] == 64
    for experiment in ("condition", "tomography"):
        assert len({tuple(probe) for probe in inverse[experiment]["sensors"]}) == 8
    t = inverse["tomography"]
    truth, fit = np.array(t["true"]), np.array(t["estimated"])
    assert all((x + 0.5) / 64 > truth[0] + truth[2] for x, _ in t["sensors"])
    assert 64 * np.linalg.norm(fit[:2] - truth[:2]) == pytest.approx(t["center_error_cells"])
    assert 100 * abs(fit[2] / truth[2] - 1) == pytest.approx(t["radius_error_pct"])
    error = np.array(t["fields"]["estimated"]) - np.array(t["fields"]["true"])
    assert np.sqrt(np.mean(error[:2] ** 2)) == pytest.approx(t["velocity_rmse"])
    assert np.sqrt(np.mean(error[2] ** 2)) == pytest.approx(t["vorticity_rmse"])
