"""Native obstacle geometry, boundary compatibility and selective ZIP reads."""

import csv
import io
import json
import runpy
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from pxd_fluid_world.cfdbench import CFDBenchCase, extract_mac_boundary_flux
from pxd_fluid_world.geometry import MaskedMACGrid, make_cavity_domain

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("problem", ["cylinder", "dam"])
def test_native_orientation_and_obstacle(tmp_path, problem):
    if problem == "dam":
        name = "dam/bc/case0015"
        params = dict(
            velocity=0.8,
            density=100,
            viscosity=0.1,
            width=1.5,
            height=0.4,
            dx=1.5 / 64,
            dy=0.4 / 64,
            barrier_height=0.1,
            barrier_width=0.05,
        )
        solid = np.zeros((64, 64), dtype=bool)
        solid[22:24, :17] = True
    else:
        name = "cylinder/geo/case0011"
        params = dict(
            vel_in=1,
            density=10,
            viscosity=0.001,
            x_min=-0.06,
            x_max=0.16,
            y_min=-0.08,
            y_max=0.06,
            radius=0.01,
        )
        x = (np.arange(64) + 0.5) * 0.22 / 64 - 0.06
        y = (np.arange(64) + 0.5) * 0.14 / 64 - 0.08
        solid = x[:, None] ** 2 + y[None, :] ** 2 <= 0.01**2

    case = ROOT / "data/cfdbench" / name
    if not (case / "case.json").exists():
        case = tmp_path / name
        case.mkdir(parents=True)
        (case / "case.json").write_text(json.dumps(params))
        values = np.arange(2 * 64 * 64).reshape(2, 64, 64) / 8192
        values[:, solid.T] *= 0.01
        np.save(case / "u.npy", values)
        np.save(case / "v.npy", values / 2)
    u, v, cond, mask, info = CFDBenchCase(case).load(dtype=torch.float64, frames=2)
    assert info["dt"] == (0.001 if problem == "cylinder" else 0.1)
    assert cond[0].item() == params.get("velocity", 1)
    np.testing.assert_array_equal(mask.numpy(), ~solid)
    for field, key in zip((u, v), ("u", "v")):
        raw = np.load(case / f"{key}.npy", mmap_mode="r")[:2].transpose(0, 2, 1)
        np.testing.assert_array_equal(field.numpy()[:, ~solid], raw[:, ~solid])
        assert field[:, solid].count_nonzero() == 0
        assert (raw[:, solid] ** 2).mean() < (raw[:, solid.T] ** 2).mean()


def test_closed_inlet_pocket_and_open_outlet_balance():
    fluid = torch.ones(12, 8, dtype=torch.bool)
    fluid[3, :3] = False
    fluid[:3, 3] = False
    grid = MaskedMACGrid(12, 8, 1.2, 0.4, name="dam", fluid_mask=fluid)
    batch = torch.randn(3, 2, 12, 8, dtype=torch.double, requires_grad=True)
    x, y = extract_mac_boundary_flux(batch, grid)
    assert y.count_nonzero() == x[:, 1:-1].count_nonzero() == x[:, 0, :4].count_nonzero() == 0
    torch.testing.assert_close(x[:, 0, 4:], batch[:, 0, 0, 4:])
    torch.testing.assert_close(x[:, 0].sum(-1), x[:, -1].sum(-1), atol=1e-14, rtol=0)
    torch.testing.assert_close(x[:, -1].diff(), batch[:, 0, -1].diff())
    x[:, -1].square().sum().backward()
    assert batch.grad[:, 0, 0, 4:].abs().sum() > 0
    assert all(
        v.count_nonzero() == 0 for v in extract_mac_boundary_flux(batch, make_cavity_domain(12, 8))
    )


def test_custom_dam_position_and_cylinder_origin(tmp_path):
    for problem, geometry in [
        ("dam", dict(dam_pos=1.0, dam_height=0.375, dam_width=0.25)),
        (
            "cylinder",
            dict(
                x_min=-1, x_max=1, y_min=-0.5, y_max=0.5, center_x=0.5, center_y=-0.25, radius=0.1
            ),
        ),
    ]:
        case = tmp_path / problem / "geo" / "case0000"
        case.mkdir(parents=True)
        params = dict(velocity=1, density=1, viscosity=0.1, **geometry)
        (case / "case.json").write_text(json.dumps(params))
        for key in ("u.npy", "v.npy"):
            np.save(case / key, np.ones((1, 8, 16)))
        _, _, _, mask, _ = CFDBenchCase(case).load()
        expected = torch.ones_like(mask)
        if problem == "dam":
            expected[8:10, :3] = False
        else:
            expected[11:13, 1:3] = False
        assert torch.equal(mask, expected)


def test_audited_partition_and_channels():
    split = runpy.run_path(str(ROOT / "benchmarks/splits_v030.py"))
    with (ROOT / "benchmarks/v030_case_audit.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert list(split["case_paths"]()) == [(r["split"], r["case"]) for r in rows]
    assert len(rows) == len({r["case"] for r in rows})
    for row in rows:
        case = row["case"]
        assert split["frame_start"](case) == int(row["first_frame"])
        assert split["frame_count"](case) == int(row["frames"])
        assert int(row["first_frame"]) + int(row["frames"]) <= int(row["native_frames"])
        if case.startswith("cylinder/"):
            assert float(row["min_u_minus_abs_v"]) == 0
            assert int(row["stationary_solid_cells"]) == 0
        if case.startswith(("dam/", "cylinder/")):
            assert float(row["rms_solid_over_fluid"]) < float(
                row["rms_transposed_solid_over_fluid"]
            )
    for problem in ("cylinder", "dam", "tube", "cavity"):
        records = [r for r in rows if r["case"].startswith(problem + "/")]
        train = [r for r in records if r["split"] == "train"]
        assert {r["case"].split("/")[1] for r in train} == {"bc", "prop", "geo"}
        assert {r["split"] for r in records} == {"train", "id", "ood_prop", "ood_geo"}
        for row in records:
            if row["split"] != "train":
                assert int(row["frames"]) == 41
            if row["split"] == "ood_prop":
                assert float(row["Re"]) > max(float(r["Re"]) for r in train)


def test_range_extraction_uses_only_tail_and_selected_members(tmp_path, monkeypatch):
    script = runpy.run_path(str(ROOT / "scripts/download_cfdbench.py"))
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        for file in ("case.json", "u.npy", "v.npy"):
            archive.writestr("case0072/" + file, b"selected")
        archive.writestr("case0073/u.npy", bytes(1 << 20))
    payload = data.getvalue()
    lengths = []

    def fetch(request):
        left, right = request.get_header("Range").removeprefix("bytes=").split("-")
        first = int(left) if left else len(payload) - int(right)
        last = int(right) if left else len(payload) - 1
        lengths.append(last - first + 1)
        stream = io.BytesIO(payload[first : last + 1])
        stream.status = 206
        stream.headers = {"Content-Range": f"bytes {first}-{last}/{len(payload)}"}
        return stream

    main = script["main"]
    monkeypatch.setitem(main.__globals__, "urlopen", fetch)
    main(["--cases", "cylinder/prop/case0072", "--output", str(tmp_path)])
    assert (tmp_path / "cylinder/prop/case0072/u.npy").read_bytes() == b"selected"
    assert not (tmp_path / "cylinder/prop/case0073").exists()
    assert len(lengths) == 2 and sum(lengths) < len(payload) // 4
