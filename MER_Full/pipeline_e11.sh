#!/usr/bin/env bash
# E11: early stopping on a per-client validation split + adaptive shrinkage towards local, CREMA-D and MELD.
set -euo pipefail
source ~/kltn-venv/bin/activate
cd /mnt/d/KLTN/MER_Full
mkdir -p logs
pids=()
for s in S1 S2 S3; do python -u e11.py --dataset crema --scenario "$s" > "logs/e11_crema_$s.log" 2>&1 & pids+=($!); done
for s in F I; do python -u e11.py --dataset meld --scenario "$s" > "logs/e11_meld_$s.log" 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
python analyze_e11.py > logs/analyze_e11.log 2>&1 || true
echo E11_DONE
