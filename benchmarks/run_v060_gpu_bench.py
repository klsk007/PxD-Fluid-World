"""Run the three online prediction experiments sequentially on one L40."""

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
        sys.exit("Use a scheduled compute allocation")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from pxd_fluid_world import __version__
from run_v030_gpu_bench import GPUWatch
from v060_dual import run_dual
from v060_wake import run_wakes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true")
    args = parser.parse_args()
    fast = args.fast_cpu
    job = os.getenv("JH_JOBID") or os.getenv("LSB_JOBID")
    device = torch.device("cpu" if fast else "cuda:0")
    mode = "smoke" if fast else "gpu"
    out = Path(f"benchmarks/v060_{mode}_benchmark.json")
    watch = GPUWatch()
    if not fast:
        if (
            not job
            or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(device) != "NVIDIA L40"
        ):
            sys.exit("Use jsub -q gpu -gpgpu 1 -n 8 on a single L40")
        watch.sample()
        if watch.other_pids:
            sys.exit(f"GPU occupied: {watch.status()}")
        threading.Thread(target=watch.monitor, daemon=True).start()
    torch.set_num_threads(1 if fast else 8)
    torch.manual_seed(606)
    start = perf_counter()
    info = dict(
        device="cpu" if fast else torch.cuda.get_device_name(device),
        cuda=torch.version.cuda,
        node=socket.gethostname(),
        python=platform.python_version(),
        executable=sys.executable,
        torch=torch.__version__,
        job=job,
        threads=torch.get_num_threads(),
        started=datetime.now(timezone.utc).isoformat(),
    )
    print(info, flush=True)
    report = dict(version=__version__, mode=mode, environment=info)

    def save():
        if not fast:
            torch.cuda.synchronize()
            watch.sample()
            report["gpu_watch"] = watch.status()
            if watch.other_pids or watch.failures:
                sys.exit(f"Exclusivity failure: {watch.status()}")
        report["elapsed_s"] = perf_counter() - start
        print(
            "Checkpoint",
            len(report["exp1"]),
            round(report["elapsed_s"], 2),
            report.get("gpu_watch"),
            flush=True,
        )
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf8"
        )
        tmp.replace(out)

    try:
        run_wakes(report, device, fast, save)
        opts = dict(sizes=(16,), trials=4, horizon=2) if fast else {}
        report["exp3"] = run_dual(device, **opts)
        save()
    finally:
        watch.stop.set()


if __name__ == "__main__":
    main()
