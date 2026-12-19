#!/usr/bin/env bash
# E17 controlled label heterogeneity (protocol v2): tests, stage a (K classes), stage b (Dirichlet), analysis.
# Needs results_e12d/full/tsel.csv (locked T0).
set -euo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
J=${NPROC:-8}
mkdir -p logs
python -m tests.test_e17 > logs/test_e17.log
grep -q '^ALL PASS' logs/test_e17.log
for st in a b; do
  python -m experiments.e17 --stage $st --seeds 5 --rounds 50 --resume --jobs $J \
    --out results_e17/$st > logs/e17${st}_full.log 2>&1
  echo "E17${st}_RUN_DONE"
done
python -m experiments.analyze_e17 > logs/analyze_e17.log 2>&1
echo E17_DONE
