#!/bin/bash
set -euo pipefail
cd /public/home/xin.chen/running/PxD_Fluid_World_v090
case "$(hostname -s)" in login*) echo "Use jsub on an L40 compute node" >&2; exit 1;; esac
test -n "${JH_JOBID:-${LSB_JOBID:-}}" || { echo "Missing scheduler allocation" >&2; exit 1; }
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
nvidia-smi
/public/home/xin.chen/apps/mlip-gpu-env/bin/python -u benchmarks/run_v090_gpu_bench.py 2>&1 | tee progress.log
nvidia-smi
