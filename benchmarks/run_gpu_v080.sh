#!/bin/bash
set -euo pipefail
cd /public/home/xin.chen/running/PxD_Fluid_World_v080
case "$(hostname -s)" in login*) echo "Use jsub on a GPU node" >&2; exit 1;; esac
test -n "${JH_JOBID:-${LSB_JOBID:-}}" || { echo "Missing scheduler allocation" >&2; exit 1; }
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
nvidia-smi
/public/home/xin.chen/apps/mlip-gpu-env/bin/python -u benchmarks/run_v080_gpu_bench.py 2>&1 | tee progress.log
