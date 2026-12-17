#!/usr/bin/env bash
# Full E04/E05 pipeline. Logs in logs/. Rerunning skips feature files that already exist.
set -euo pipefail
source ~/kltn-venv/bin/activate
cd /mnt/d/KLTN/MER_Full
mkdir -p logs
RAW=/mnt/d/KLTN/data/crema_raw
if [ ! -f crema_full_hand.npz ]; then
  python -u prepare_full.py hand "$RAW" crema_full_hand.npz > logs/prepare_hand.log 2>&1
fi
if [ ! -f crema_full_emb.npz ]; then
  python -u prepare_full.py emb "$RAW" crema_full_emb.npz > logs/prepare_emb.log 2>&1
fi
python -u run_full.py hand > logs/run_hand.log 2>&1 & h=$!
python -u run_full.py emb > logs/run_emb.log 2>&1 & e=$!
wait "$h"; wait "$e"
python -u analyze_full.py > logs/analyze.log 2>&1
echo PIPELINE_DONE
