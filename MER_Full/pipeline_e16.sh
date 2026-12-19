#!/usr/bin/env bash
# E16 label scarcity (protocol v2): tests, stage a (budgets 5-40), stage b (tiers), analysis.
# Budget 'full' reuses results_e13/base and results_e15/{a,c}; needs results_e12d/full/tsel.csv.
set -euo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
J=${NPROC:-8}
mkdir -p logs
python -m tests.test_e16 > logs/test_e16.log
grep -q '^ALL PASS' logs/test_e16.log
for st in a b; do
  python -m experiments.e16 --stage $st --seeds 5 --rounds 50 --resume --jobs $J \
    --out results_e16/$st > logs/e16${st}_full.log 2>&1
  echo "E16${st}_RUN_DONE"
done
python -m experiments.analyze_e16 > logs/analyze_e16.log 2>&1
echo E16_DONE
