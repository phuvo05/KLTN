#!/usr/bin/env bash
# E12d -> E12e -> E12f -> E13 (docs/EXPERIMENT_PLAN.md sprint 1 + E13). Every runner resumes: re-running skips finished
# jobs whose config hash matches. E12e, E12f and E13 take the softmax T chosen on validation in E12d.
set -euo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
J=${NPROC:-8}
mkdir -p logs
for t in test_stats test_e12d test_e12e test_e12f test_e13; do python -m tests.$t > logs/$t.log 2>&1; done
python -m experiments.e12d_temperature --dataset all --scenario all --seeds 5 --rounds 50 --resume --jobs $J \
  --out results_e12d/full >> logs/e12d_full.log 2>&1
python -m experiments.analyze_e12d --runs results_e12d/full --e12c "$(ls -d raw_ns_check.*/results_e12 2>/dev/null | head -1)" \
  > logs/analyze_e12d.log 2>&1
python -m experiments.e12e_factorial --dataset all --scenario all --seeds 5 --rounds 50 --resume --jobs $J \
  --tsel results_e12d/full/tsel.csv --out results_e12e/full >> logs/e12e_full.log 2>&1
python -m experiments.analyze_e12e --runs results_e12e/full > logs/analyze_e12e.log 2>&1
python -m experiments.e12f_crossfit --dataset all --scenario all --seeds 5 --rounds 50 --resume --jobs $J \
  --tsel results_e12d/full/tsel.csv --out results_e12f/full >> logs/e12f_full.log 2>&1
python -m experiments.analyze_e12f --runs results_e12f/full > logs/analyze_e12f.log 2>&1
python -m experiments.e13_mixing --dataset all --scenario all --seeds 5 --rounds 50 --resume --jobs $J \
  --tsel results_e12d/full/tsel.csv --out results_e13/base >> logs/e13_base.log 2>&1
python -m experiments.analyze_e13 --base results_e13/base --out results_e13/mix > logs/analyze_e13.log 2>&1
echo E12D_E13_DONE
