"""ZIP layout, retention, and safe interrupted-download recovery."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import pytest

SCRIPT = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "download_cfdbench.py"))


@pytest.mark.parametrize("keep", [True, False])
def test_hub_zip_retention_and_real_case_paths(tmp_path, monkeypatch, keep):
    def fetch(*, repo_id, repo_type, local_dir, allow_patterns):
        assert (repo_id, repo_type) == ("chen-yingfa/CFDBench", "dataset")
        assert allow_patterns == ["tube.zip", "cavity.zip", "cylinder/geo.zip"]
        (local_dir / "cylinder").mkdir(parents=True, exist_ok=True)
        for archive, case in zip(allow_patterns, ("geo/case0150", "geo/case0001", "case0003")):
            with ZipFile(local_dir / archive, "w") as bundle:
                for name in ("u.npy", "v.npy", "case.json", "u.png", "u_0001.png"):
                    bundle.writestr(f"{case}/{name}", name.encode())
                bundle.writestr("../escaped", b"ignored")
                bundle.writestr("bc/case0000/u.npy", b"ignored")
        return local_dir

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=fetch))
    args = ["--problem", "tube", "cavity", "cylinder", "--subset", "geo", "--output", str(tmp_path)]
    if keep:
        args.append("--keep-zip")
    SCRIPT["main"](args)
    assert len(list(tmp_path.rglob("*.zip"))) == (3 if keep else 0)
    for case in ("tube/geo/case0150", "cavity/geo/case0001", "cylinder/geo/case0003"):
        assert {p.name for p in (tmp_path / case).iterdir()} == {"u.npy", "v.npy", "case.json"}
    assert not list(tmp_path.rglob("escaped"))
    assert not (tmp_path / "tube" / "bc").exists()


def test_corrupt_zip_case_and_conflicting_local_data(tmp_path):
    archive = tmp_path / "tube.zip"
    target = tmp_path / "tube/bc/case0000"
    with ZipFile(archive, "w") as bundle:
        for name in ("u.npy", "case.json"):
            bundle.writestr(f"tube/bc/case0000/{name}", b"abc")
    extract = SCRIPT["_extract"]
    with pytest.raises(ValueError, match="incomplete"):
        extract(archive, tmp_path, "tube", ["bc"])
    assert not target.exists()
    with ZipFile(archive, "a") as bundle:
        bundle.writestr("tube/bc/case0000/v.npy", b"abc")
    target.mkdir(parents=True)
    (target / "case.json").write_bytes(b"xyz")
    with pytest.raises(FileExistsError, match="Conflicting"):
        extract(archive, tmp_path, "tube", ["bc"])
    assert not (target / "u.npy").exists()
    (target / "case.json").write_bytes(b"abc")
    extract(archive, tmp_path, "tube", ["bc"])
    assert (target / "v.npy").read_bytes() == b"abc"


def test_reject_symlinked_member(tmp_path):
    archive = tmp_path / "dam.zip"
    with ZipFile(archive, "w") as bundle:
        link = ZipInfo("prop/case0002/u.npy")
        link.external_attr = 0o120777 << 16
        bundle.writestr(link, b"../other")
    with pytest.raises(ValueError, match="symlink"):
        SCRIPT["_extract"](archive, tmp_path, "dam", ["prop"])
