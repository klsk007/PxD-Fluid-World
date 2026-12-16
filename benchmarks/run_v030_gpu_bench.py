"""Sequential v0.3 GPU measurements or a synthetic CPU pipeline check."""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    if socket.gethostname().split(".")[0] in {"login01", "login02"}:
        sys.exit("Submit this benchmark via jsub on a GPU node")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from pxd_fluid_world import __version__


class GPUWatch:
    """Sample compute processes on the single-GPU nodes of the shared queue."""

    def __init__(self):
        self.samples = 0
        self.other_pids = set()
        self.failures = 0
        self.stop = threading.Event()

    def sample(self):
        pids = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
        )
        self.other_pids.update({int(p) for p in pids.split()} - {os.getpid()})
        self.samples += 1

    def monitor(self):
        while not self.stop.wait(10):
            try:
                self.sample()
            except (OSError, ValueError, subprocess.CalledProcessError):
                self.failures += 1

    def status(self):
        return dict(
            samples=self.samples,
            other_compute_pids=sorted(self.other_pids),
            failed_samples=self.failures,
            interval_s=10,
        )


def run(part, root, device, fast):
    torch.manual_seed(2026)
    if part == "cfdbench":
        from cfdbench_v030 import run_cfdbench

        return run_cfdbench(root, device, fast)
    from inverse_v030 import run_scaling, run_tomography

    return (run_scaling if part == "scaling" else run_tomography)(device, fast)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-cpu", action="store_true")
    parser.add_argument("--data-root", type=Path, default=Path("data/cfdbench"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    fast = args.fast_cpu
    job = os.getenv("JH_JOBID") or os.getenv("LSB_JOBID")
    if not fast and (not job or torch.cuda.device_count() != 1):
        parser.error("Use a single-GPU jsub allocation or --fast-cpu")
    device = torch.device("cpu" if fast else "cuda:0")
    torch.set_num_threads(1 if fast else 8)
    mode = "smoke" if fast else "gpu"
    out = args.output or Path(f"benchmarks/v030_{mode}_benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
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
    if not fast:
        watch = GPUWatch()
        watch.sample()
        if watch.other_pids:
            sys.exit("GPU occupied. Choose an idle node before timing.")
        threading.Thread(target=watch.monitor, daemon=True).start()

    # Save completed experiments atomically so that partial output is recoverable.
    for part in ("cfdbench", "tomography", "scaling"):
        start = perf_counter()
        stamp = datetime.now(timezone.utc).isoformat()
        report[part] = run(part, args.data_root, device, fast)
        if not fast:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            watch.sample()
            report["gpu_watch"] = watch.status()
        report["runs"][part] = dict(started=stamp, seconds=perf_counter() - start)
        print(part, report["runs"][part], report.get("gpu_watch"), flush=True)
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf8"
        )
        tmp.replace(out)
    if not fast:
        watch.stop.set()


if __name__ == "__main__":
    main()
