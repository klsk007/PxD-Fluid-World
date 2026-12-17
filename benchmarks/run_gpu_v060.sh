#!/bin/bash
set -euo pipefail
cd /public/home/xin.chen/running/PxD_Fluid_World_v060
case "$(hostname -s)" in login01|login02) echo "Submit via jsub -q gpu -gpgpu 1 -n 8" >&2; exit 1;; esac
test -n "${JH_JOBID:-${LSB_JOBID:-}}" || { echo "Missing scheduler allocation" >&2; exit 1; }
nvidia-smi
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
/public/home/xin.chen/apps/mlip-gpu-env/bin/python -u benchmarks/run_v060_gpu_bench.py "$@" 2>&1 | tee progress.log
