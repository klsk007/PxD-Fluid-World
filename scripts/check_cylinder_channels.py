"""Validate interpolated channel identities against a matching raw Fluent export.

Run locally after downloading the v0.3 subset. Only one raw ZIP member is read.
The native mesh is binned onto the 64² lattice for an independent spot check.
"""

import argparse
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from download_cfdbench import HTTPRangeFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks")]

from pxd_fluid_world import CFDBenchCase, MaskedMACGrid, estimate_cylinder_velocity  # noqa: E402
from splits_v030 import frame_count, frame_start  # noqa: E402


def check(root, case, raw_bytes):
    stream = io.BytesIO(raw_bytes)
    labels = stream.readline().decode().split()
    mesh = dict(zip(labels, np.loadtxt(stream).T))
    x, y = mesh["x-coordinate"], mesh["y-coordinate"]
    # The raw mesh includes the boundary nodes. Exclude empty bins rather than
    # specifying a fill rule that could bias the comparison inside the obstacle.
    i, j = [np.floor(63 * (a - a.min()) / np.ptp(a)).astype(int) for a in (x, y)]
    index = 64 * i + j
    n = np.bincount(index, minlength=64**2).reshape(64, 64)
    path = root / case
    fields = [np.load(path / name, mmap_mode="r") for name in ("u.npy", "v.npy")]
    t = 1 if len(fields[0]) == frame_count(case) else frame_start(case) + 1
    u, v = (a[t].T for a in fields)
    _, _, cond, fluid, _ = CFDBenchCase(path).load(dtype=torch.float64, frames=1)
    grid = MaskedMACGrid(64, 64, *cond[-2:].tolist(), fluid_mask=fluid, name="cylinder")
    proxy = estimate_cylinder_velocity(*(torch.from_numpy(a.copy()) * fluid for a in (u, v)), grid)[
        1
    ]
    valid = (n > 0) & fluid.numpy()
    rows = {}
    for name in ("velocity-magnitude", "x-velocity", "y-velocity"):
        total = np.bincount(index, weights=mesh[name], minlength=64**2).reshape(64, 64)
        raw = total[valid] / n[valid]
        stats = {"raw_rms": float(np.mean(raw**2) ** 0.5)}
        for label, channel in (("u.npy", u), ("v.npy", v), ("transverse_proxy", proxy.numpy())):
            stats[label + "_rmse"] = float(np.mean((raw - channel[valid]) ** 2) ** 0.5)
        rows[name] = stats
    return {
        "case": case,
        "frame": frame_start(case) + 1,
        "mesh_nodes": len(x),
        "nonempty_fluid_bins": int(valid.sum()),
        "comparison": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/cfdbench"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/v030_cylinder_check.json"))
    args = parser.parse_args()
    case = "cylinder/bc/case0010"
    url = "https://huggingface.co/datasets/chen-yingfa/CFDBench-raw/resolve/main/04_cylinderflow/case10.zip"
    member = "data10-0702.txt"
    with HTTPRangeFile(url) as stream, ZipFile(stream) as bundle:
        result = check(args.root, case, bundle.read(member))
    result.update(source=url, member=member)
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    args.output.write_text(report + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
