#!/usr/bin/env bash
# E12b: revised CEB - donor-specific prior ('donor'), single best donor (T = 0), smaller T on CREMA-D.
# One process per (dataset, scenario, variant, T), existing outputs are skipped, at most 8 at once.
set -uo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi  # WSL venv; Colab uses system python
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
{
  for sc in S1 S2 S3; do
    for t in 0 .0003 .001 .003 .01; do echo "crema $sc donor $t"; done
    for t in 0 .0003; do echo "crema $sc raw $t"; done
    echo "crema $sc ceb .0003"
  done
  for sc in F I; do for t in .003 .01 .03; do echo "meld $sc donor $t"; done; done
} | while read ds sc v t; do
  [ -f "results_e12/${ds}_${sc}_${v}_T${t#.}.pkl" ] || echo "$ds $sc $v $t"
done | xargs -P ${NPROC:-8} -L 1 bash -c 'python -u e12.py --dataset $0 --scenario $1 --variants $2 --temps $3 --tag _$2_T${3#.} > logs/e12_$0_$1_$2_$3.log 2>&1'
echo E12B_DONE
