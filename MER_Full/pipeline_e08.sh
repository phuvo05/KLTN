#!/usr/bin/env bash
# E08: 5 seeds in parallel, 100 rounds each, E05 embeddings.
set -euo pipefail
source ~/kltn-venv/bin/activate
cd /mnt/d/KLTN/MER_Full
mkdir -p logs
rm -f results_e08/emb_curves*.csv
pids=()
for s in 0 1 2 3 4; do
  python -u e08.py --seeds 1 --seed0 "$s" > "logs/e08_s$s.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo E08_DONE
