#!/usr/bin/env bash
# E12 + E12b from scratch with the exact grids of the report (one process per dataset/scenario/variant/T,
# existing outputs skipped, so the script can be re-run after a disconnect). Needs results_e11/*.pkl (pipeline_e11.sh).
set -uo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi  # WSL venv; Colab uses system python
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs results_e12
{
  for sc in S1 S2 S3; do
    for t in .0003 .001 .003 .01 .03; do echo "crema $sc ceb $t"; done
    for t in 0 .0003 .001 .003 .01 .03; do echo "crema $sc raw $t"; done
    for t in .001 .003 .01 .03; do echo "crema $sc ceb_ns $t"; done
    for t in 0 .0003 .001 .003 .01; do echo "crema $sc donor $t"; done
  done
  for sc in F I; do for v in ceb raw ceb_ns donor; do for t in .003 .01 .03; do echo "meld $sc $v $t"; done; done; done
} | while read ds sc v t; do
  [ -f "results_e12/${ds}_${sc}_${v}_T${t#.}.pkl" ] || echo "$ds $sc $v $t"
done | xargs -P ${NPROC:-8} -L 1 bash -c 'python -u e12.py --dataset $0 --scenario $1 --variants $2 --temps $3 --tag _$2_T${3#.} > logs/e12_$0_$1_$2_$3.log 2>&1'
python analyze_e12.py > logs/analyze_e12.log 2>&1
echo E12_ALL_DONE
