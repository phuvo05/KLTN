#!/usr/bin/env bash
# E08: 5 seeds in parallel, 100 rounds each, E05 embeddings.
set -euo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi  # WSL venv; Colab uses system python
cd "$(dirname "$0")"
mkdir -p logs
rm -f results_e08/emb_curves*.csv
pids=()
for s in 0 1 2 3 4; do
  python -u e08.py --seeds 1 --seed0 "$s" > "logs/e08_s$s.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo E08_DONE
