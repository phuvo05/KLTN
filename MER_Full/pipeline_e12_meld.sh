#!/usr/bin/env bash
# E12 on MELD: one process per scenario x variant (CREMA-D runs in pipeline_e12.sh).
set -euo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi  # WSL venv; Colab uses system python
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=()
for s in F I; do for v in ceb raw ceb_ns; do
  python -u e12.py --dataset meld --scenario "$s" --variants "$v" --tag "_$v" > "logs/e12_meld_${s}_$v.log" 2>&1 & pids+=($!)
done; done
for p in "${pids[@]}"; do wait "$p"; done
echo E12_MELD_DONE
