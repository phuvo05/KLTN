#!/usr/bin/env bash
# E14a-E14d runs (protocol v2) then the analyzers; E14e is analysis only (reliability, cost).
# Needs results_e12d/full/tsel.csv and results_e13/base (v2 Local / FedMSplit / Yin / Raw). Every runner resumes.
set -euo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
J=${NPROC:-8}
mkdir -p logs
python -m tests.test_stats > logs/test_stats.log 2>&1
python -m tests.test_e14 > logs/test_e14.log 2>&1
for st in a b c d; do
  python -m experiments.e14 --stage $st --dataset all --scenario all --protocol v2 --seeds 5 --rounds 50 --resume \
    --jobs $J --tsel results_e12d/full/tsel.csv --out results_e14$st/full >> logs/e14${st}_full.log 2>&1
  echo "E14${st}_RUN_DONE"
done
python -m experiments.analyze_e14 --stage all > logs/analyze_e14.log 2>&1
echo E14_DONE
