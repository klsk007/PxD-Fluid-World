#!/bin/bash
set -eu
cd /path/to/hpc_home/running/PxD_Fluid_World_v040
case "$(hostname -s)" in login01|login02) echo "Submit via jsub -q gpu -gpgpu 1 -n 8" >&2; exit 1;; esac
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
exec /path/to/hpc_home/apps/mlip-gpu-env/bin/python -u benchmarks/run_v040_gpu_bench.py "$@"
