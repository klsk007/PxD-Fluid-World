#!/bin/bash
set -eu
cd /path/to/hpc_home/running/PxD_Fluid_World_v020
case "$(hostname -s)" in login01|login02) echo "Use jsub -q gpu -gpgpu 1 -n 8" >&2; exit 1;; esac
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
exec /path/to/hpc_home/apps/mlip-gpu-env/bin/python -u benchmarks/run_v020_gpu_bench.py "$@"
