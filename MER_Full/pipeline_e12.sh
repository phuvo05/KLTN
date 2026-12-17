#!/usr/bin/env bash
# E12: conditional empirical-Bayes transfer utility (ceb) + ablations (raw, ceb_ns), T grid, CREMA-D and MELD.
set -euo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi  # WSL venv; Colab uses system python
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
pids=()
for s in S1 S2 S3; do python -u e12.py --dataset crema --scenario "$s" > "logs/e12_crema_$s.log" 2>&1 & pids+=($!); done
for s in F I; do python -u e12.py --dataset meld --scenario "$s" > "logs/e12_meld_$s.log" 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
echo E12_DONE
