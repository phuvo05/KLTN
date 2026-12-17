#!/usr/bin/env bash
# E12 extra temperature T = .001 on CREMA-D (the chosen T was at the grid edge .003).
set -uo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi  # WSL venv; Colab uses system python
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for sc in S1 S2 S3; do for v in ceb raw ceb_ns; do echo "crema $sc $v .001"; done; done |
  xargs -P ${NPROC:-3} -L 1 bash -c 'python -u e12.py --dataset $0 --scenario $1 --variants $2 --temps $3 --tag _$2_T${3#.} > logs/e12_$0_$1_$2_$3.log 2>&1'
echo E12_T001_DONE
