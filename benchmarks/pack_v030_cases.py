"""Audit native CFDBench records and pack the fixed v0.3.0 windows on Windows."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from splits_v030 import case_paths, frame_count, frame_start

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pxd_fluid_world.cfdbench import CFDBenchCase


def audit(path: Path, case: str, split: str, seen: dict[bytes, str]):
    """Check geometry against raw data *before* applying the loader's obstacle mask."""
    start, count = frame_start(case), frame_count(case)
    _, _, cond, fluid, info = CFDBenchCase(path).load(frames=1, dtype=torch.float64)
    u, v = [
        np.load(path / name, mmap_mode="r")[start : start + count] for name in ("u.npy", "v.npy")
    ]
    if u.shape != v.shape or u.shape != (count, 64, 64) or not info["valid_conditions"]:
        raise ValueError(f"Invalid shape or conditions: {case}")
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError(f"Non-finite data: {case}")
    for a, b in zip(u, v):
        digest = hashlib.sha256(a.tobytes() + b.tobytes()).digest()
        previous = seen.setdefault(digest, case)
        if previous != case:
            raise ValueError(f"Duplicated frame across {previous} and {case}")

    # On disk, row = y and column = x. Keep source channels unmodified.
    solid = ~fluid.numpy().T
    power = (u**2 + v**2).mean(axis=0)
    if info["problem"] in ("dam", "cylinder"):
        if not solid.any() or power[solid].mean() >= power[solid.T].mean():
            raise ValueError(f"Check geometry, coordinates or array axes: {case}")
    driven = u[:, -1, :] if info["problem"] == "cavity" else u[:, :, 0]
    row = {
        "case": case,
        "split": split,
        "native_frames": info["frames"],
        "first_frame": start,
        "frames": count,
        "u_bc": float(cond[0]),
        "Re": float(cond[3]),
        "first_driven_mean": driven[0].mean(),
        "second_driven_mean": driven[1].mean(),
        "first_v_inlet_mean": v[0, :, 0].mean(),
        "min_u_minus_abs_v": (u - abs(v)).min(),
        "solid_cells": solid.sum(),
        "stationary_solid_cells": ((power == 0) & solid).sum(),
        "rms_solid_over_fluid": np.sqrt(power[solid].mean() / power[~solid].mean())
        if solid.any()
        else "",
        "rms_transposed_solid_over_fluid": np.sqrt(power[solid.T].mean() / power[~solid].mean())
        if solid.any()
        else "",
    }
    return row, (u, v)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/cfdbench"))
    parser.add_argument("--output", type=Path, default=Path("data/v030_cases.zip"))
    parser.add_argument("--audit", type=Path, default=Path("benchmarks/v030_case_audit.csv"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    seen = {}
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".zip.part")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=2) as bundle:
        for split, case in case_paths():
            path = args.root / case
            row, fields = audit(path, case, split, seen)
            rows.append(row)
            prefix = f"data/cfdbench/{case}"
            bundle.write(path / "case.json", f"{prefix}/case.json")
            for key, array in zip(("u.npy", "v.npy"), fields):
                with bundle.open(f"{prefix}/{key}", "w") as f:
                    np.save(f, array)
    with ZipFile(temporary) as bundle:
        if bad := bundle.testzip():
            raise ValueError(f"CRC failure for {bad}")
    temporary.replace(args.output)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    with args.audit.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} cases in {args.output}, {len(seen)} unique frames")


if __name__ == "__main__":
    main()
