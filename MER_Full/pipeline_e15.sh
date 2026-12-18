#!/usr/bin/env bash
# E15 adaptive temperature (protocol v2): tests, stages a-d (resume by config hash), analysis.
# Needs results_e12d/full/tsel.csv, results_e13/base and results_e14a/full (bridge check).
set -euo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
J=${NPROC:-8}
mkdir -p logs
python -m tests.test_e15 > logs/test_e15.log
for st in a b c d; do
  python -m experiments.e15 --stage $st --dataset all --scenario all --seeds 5 --rounds 50 --resume --jobs $J \
    --out results_e15/$st > logs/e15${st}_full.log 2>&1
  echo "E15${st}_RUN_DONE"
done
python -m experiments.analyze_e15 > logs/analyze_e15.log 2>&1
echo E15_DONE
