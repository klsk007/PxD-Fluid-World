"""GPU suite. Use --fast-cpu for a small, explicitly synthetic smoke run."""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pxd_fluid_world import __version__

PARTS = ("solver", "cfdbench", "inverse")


def run(part, device, fast, root):
    torch.manual_seed(2026)
    if part == "solver":
        from solver_v020 import run_solver

        return run_solver(device, fast)
    if part == "cfdbench":
        from cfdbench_v020 import run_cfdbench

        return run_cfdbench(root, device, fast)
    from inverse_v020 import run_inverse

    return run_inverse(device, fast)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true")
    parser.add_argument("--part", choices=PARTS)
    parser.add_argument("--data-root", type=Path, default=Path("data/cfdbench"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--merge", type=Path, help="Combine per-experiment GPU JSON from directory")
    args = parser.parse_args()
    if socket.gethostname().split(".")[0] in {"login01", "login02"}:
        parser.error("Submit from the project directory via jsub on the GPU queue")
    mode = "smoke" if args.fast_cpu else "gpu"
    out = args.output or Path(f"benchmarks/v020_{mode}_{args.part or 'benchmark'}.json")
    result = {"version": __version__, "mode": mode, "runs": {}}
    if args.merge:
        if args.fast_cpu or args.part:
            parser.error("Merge expects the three full GPU reports")
        for name in PARTS:
            part = json.loads((args.merge / f"v020_gpu_{name}.json").read_text())
            if part["mode"] != "gpu" or part["version"] != result["version"]:
                parser.error(f"Unexpected report for {name}")
            result["runs"][name] = part["runs"][name]
            result[name] = part[name]
    else:
        if not args.fast_cpu and not torch.cuda.is_available():
            parser.error("CUDA required. Use --fast-cpu only for smoke testing")
        torch.set_num_threads(1 if args.fast_cpu else 8)
        device = torch.device("cpu" if args.fast_cpu else "cuda:0")
        info = dict(
            device="cpu" if args.fast_cpu else torch.cuda.get_device_name(device),
            cuda=torch.version.cuda,
            node=socket.gethostname(),
            python=platform.python_version(),
            executable=sys.executable,
            torch=torch.__version__,
            job=os.getenv("JH_JOBID") or os.getenv("LSB_JOBID"),
            threads=torch.get_num_threads(),
        )
        print(info, flush=True)
        for name in [args.part] if args.part else PARTS:
            start = perf_counter()
            stamp = datetime.now(timezone.utc).isoformat()
            result[name] = run(name, device, args.fast_cpu, args.data_root)
            result["runs"][name] = dict(**info, started=stamp, seconds=perf_counter() - start)
            print(name, result["runs"][name], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(out)


if __name__ == "__main__":
    main()
