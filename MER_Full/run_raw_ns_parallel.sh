#!/usr/bin/env bash
# Parallel version of archive/KLTN_raw_ns_patch/run_raw_ns.sh: same fresh output folder, same T grids, raw and raw_ns,
# 5 seeds, 50 rounds, but one process per (scenario, variant, T), at most 8 at once. Run from MER_Full in WSL.
set -euo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi  # WSL venv; Colab uses system python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=$PWD
test -f e12.py
dest=$(mktemp -d "$root/raw_ns_check.XXXXXX")
echo "Output: $dest"
mkdir "$dest/results_e11" "$dest/results_e12" "$dest/logs"
for sc in crema_S1 crema_S2 crema_S3 meld_F meld_I; do
  test -s "results_e11/$sc.pkl" || { echo "Missing results_e11/$sc.pkl"; exit 1; }
  ln -s "$root/results_e11/$sc.pkl" "$dest/results_e11/$sc.pkl"
done
for sc in S1 S2 S3 F I; do
  ds=crema; grid="0 .0003 .001 .003 .01 .03"
  if [[ $sc == F || $sc == I ]]; then ds=meld; grid=".003 .01 .03"; fi
  for v in raw raw_ns; do for t in $grid; do echo "$ds $sc $v $t"; done; done
done | DEST="$dest" xargs -P ${NPROC:-8} -L 1 bash -c 'python -u e12.py --dataset $0 --scenario $1 --seeds 5 --rounds 50 --variants $2 --temps $3 --tag _$2_T${3#.} --out "$DEST/results_e12" > "$DEST/logs/$0_$1_$2_$3.log" 2>&1'
cd "$dest"
python "$root/analyze_e12.py" > analysis.log
echo "See $dest/results_e12/client_balanced.csv and contrasts.csv"
