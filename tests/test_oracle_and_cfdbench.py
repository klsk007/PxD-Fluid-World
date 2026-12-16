"""CFDBench layout, metadata, and oracle-backed dataset tests."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from pxd_fluid_world.cfdbench import CFDBenchDataset, SyntheticCFDBenchDataset


def _save_case(root, name, u, v, **params):
    path = root / name
    path.mkdir(parents=True)
    np.save(path / "u.npy", u)
    np.save(path / "v.npy", v)
    (path / "case.json").write_text(json.dumps(params), encoding="utf-8")


def test_native_cases_and_default_collation(tmp_path):
    u = np.arange(3 * 6 * 10).reshape(3, 6, 10)
    _save_case(
        tmp_path,
        "cavity/bc/case0000",
        u,
        -u,
        vel_top=1.5,
        density=2,
        viscosity=0.01,
        width=1.0,
        height=0.5,
    )
    _save_case(
        tmp_path,
        "cylinder/prop/case0001",
        u,
        -u,
        vel_in=0.3,
        density=10,
        viscosity=0.001,
        radius=0.025,
        x_min=-0.06,
        x_max=0.14,
        y_min=-0.06,
        y_max=0.06,
    )
    data = CFDBenchDataset(tmp_path, dtype=torch.float64, frames=2)
    assert len(data) == 2
    x, y, cond, mask, meta = next(iter(DataLoader(data, batch_size=2)))
    assert x.shape == y.shape == (2, 2, 10, 6)
    assert mask.shape == (2, 10, 6) and mask.dtype == torch.bool
    assert x[0, 1, 3, 5] == u[1, 5, 3] and torch.equal(x, -y)
    assert meta["subset"] == ["bc", "prop"]
    assert meta["problem"] == ["cavity", "cylinder"]
    expected = [[1.5, 2, 0.01, 150, 1, 0.5], [0.3, 10, 0.001, 360, 0.2, 0.12]]
    torch.testing.assert_close(cond, torch.tensor(expected, dtype=torch.float64))
    assert mask[0].all()
    assert not mask[1, 2:4, 2:4].any() and (~mask[1]).sum() == 4
    assert not x[1, :, ~mask[1]].any()
    assert len(CFDBenchDataset(tmp_path, "cylinder", ["prop", "geo"])) == 1
    with pytest.raises(ValueError, match="Requested"):
        CFDBenchDataset(tmp_path, frames=4)[0]


def test_persistent_zero_detection_uses_all_frames(tmp_path):
    v = np.ones((3, 6, 10))
    v[0] = 0
    v[:, 2:4, 4:6] = 0
    _save_case(tmp_path, "cylinder/geo/case0003", v * 0, v, u_in=0.6, mu=0.02, rho=1.0, dt=0.01)
    _, _, _, mask, meta = CFDBenchDataset(tmp_path, frames=1)[0]
    assert meta["dt"] == 0.01
    assert torch.equal(mask, torch.from_numpy(v[1].T).bool())


def test_dam_barrier_position(tmp_path):
    u = np.ones((2, 8, 30))
    _save_case(
        tmp_path,
        "dam/bc/case0000",
        u,
        u * 0,
        velocity=0.05,
        density=100,
        viscosity=0.1,
        width=1.5,
        height=0.4,
        barrier_height=0.1,
        barrier_width=0.05,
    )
    _, _, _, mask, _ = CFDBenchDataset(tmp_path)[0]
    assert not mask[10, :2].any() and (~mask).sum() == 2


def test_oracle_cases_deterministic_and_collatable():
    data = SyntheticCFDBenchDataset(2, problems=["cavity", "cylinder"], nx=10, ny=8, steps=2)
    state = torch.get_rng_state()
    first = data[0]
    assert torch.equal(torch.get_rng_state(), state)
    u, v, cond, mask, meta = next(iter(DataLoader(data, batch_size=2)))
    assert u.shape == v.shape == (2, 3, 10, 8)
    assert meta["problem"] == ["cavity", "cylinder"]
    assert not torch.equal(cond[0], cond[1])
    assert torch.equal(first[0], u[0]) and not torch.equal(u[:, 0], u[:, -1])
    assert (~mask[1]).any() and not u[1, :, ~mask[1]].any()


def test_download_archive_selection_and_safe_extraction(tmp_path, monkeypatch):
    def download(*, repo_id, repo_type, local_dir, allow_patterns):
        assert repo_id == "chen-yingfa/CFDBench" and repo_type == "dataset"
        assert set(allow_patterns) == {"cavity.zip", "cylinder/bc.zip", "cylinder/prop.zip"}
        (local_dir / "cylinder").mkdir(parents=True)
        for name in allow_patterns:
            with ZipFile(local_dir / name, "w") as archive:
                prefixes = ["bc/", "geo/", "prop/"] if name == "cavity.zip" else [""]
                for prefix in prefixes:
                    archive.writestr(prefix + "../unwanted", b"")
                    for member in ("case.json", "u.npy", "v.npy"):
                        archive.writestr(prefix + "case0000/" + member, b"data")
        return str(local_dir)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    script = Path(__file__).parents[1] / "scripts/download_cfdbench.py"
    main = runpy.run_path(str(script))["main"]
    main(["--problem", "cavity", "cylinder", "--subset", "bc", "prop", "--output", str(tmp_path)])
    assert len(list(tmp_path.glob("*/*/case0000/*"))) == 12
    assert not (tmp_path / "cavity/geo").exists()
    assert not list(tmp_path.rglob("unwanted"))
