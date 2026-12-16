"""Run all three non-twin experiments sequentially in one isolated GPU allocation."""

import argparse
import json
import os
import platform
import socket
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    if socket.gethostname().split(".")[0] in {"login01", "login02"}:
        sys.exit("Submit via jsub on a GPU node")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from pxd_fluid_world import __version__
from inverse_v050 import SEED, run_matrix, run_noise, run_wake
from solver_v050 import run_solver
from run_v030_gpu_bench import GPUWatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    fast = args.fast_cpu
    job = os.getenv("JH_JOBID") or os.getenv("LSB_JOBID")
    if not fast and (not job or torch.cuda.device_count() != 1):
        parser.error("Use a single-GPU jsub allocation or --fast-cpu")
    device = torch.device("cpu" if fast else "cuda:0")
    mode = "smoke" if fast else "gpu"
    out = args.output or Path(f"benchmarks/v050_{mode}_benchmark.json")
    if fast and out.name == "v050_gpu_benchmark.json":
        parser.error("refusing to replace the GPU report with smoke data")
    out.parent.mkdir(parents=True, exist_ok=True)
    watch = GPUWatch()
    if not fast:
        if "L40" not in torch.cuda.get_device_name(device):
            sys.exit("Expected a single L40 GPU")
        watch.sample()
        if watch.other_pids:
            sys.exit("GPU occupied. Choose an idle node before timing.")
        threading.Thread(target=watch.monitor, daemon=True).start()
    torch.set_num_threads(1 if fast else 8)
    torch.manual_seed(SEED)
    info = dict(
        device="cpu" if fast else torch.cuda.get_device_name(device),
        cuda=torch.version.cuda,
        node=socket.gethostname(),
        python=platform.python_version(),
        executable=sys.executable,
        torch=torch.__version__,
        job=job,
        threads=torch.get_num_threads(),
    )
    print(info, flush=True)
    report = dict(version=__version__, mode=mode, environment=info, runs={})
    try:
        for part, run in (
            ("solver", run_solver),
            ("matrix", run_matrix),
            ("wake", run_wake),
            ("noise", run_noise),
        ):
            print("Starting", part, flush=True)
            start = perf_counter()
            stamp = datetime.now(timezone.utc).isoformat()
            report[part] = run(device, fast)
            if not fast:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                watch.sample()
                report["gpu_watch"] = watch.status()
                if watch.other_pids or watch.failures:
                    sys.exit(f"Could not verify GPU exclusivity: {watch.status()}")
            report["runs"][part] = dict(started=stamp, seconds=perf_counter() - start)
            print(part, report["runs"][part], report.get("gpu_watch"), flush=True)
            tmp = out.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf8"
            )
            tmp.replace(out)
    finally:
        watch.stop.set()


if __name__ == "__main__":
    main()
