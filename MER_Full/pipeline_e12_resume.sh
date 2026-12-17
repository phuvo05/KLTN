#!/usr/bin/env bash
# E12 resume: one process per (dataset, scenario, variant, T), each writes its own file; at most 8 at once.
set -uo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi  # WSL venv; Colab uses system python
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
jobs=()
for ds_sc in crema:S1 crema:S2 meld:F; do
  ds=${ds_sc%:*}; sc=${ds_sc#*:}
  for v in ceb raw ceb_ns; do for t in .003 .01 .03; do
    f="results_e12/${ds}_${sc}_${v}_T${t#.}.pkl"
    [ -f "$f" ] || jobs+=("$ds $sc $v $t")
  done; done
done
printf '%s\n' "${jobs[@]}" | xargs -P ${NPROC:-8} -L 1 bash -c 'python -u e12.py --dataset $0 --scenario $1 --variants $2 --temps $3 --tag _$2_T${3#.} > logs/e12_$0_$1_$2_$3.log 2>&1'
echo E12_RESUME_DONE
