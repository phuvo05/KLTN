#!/usr/bin/env bash
# E10: MELD features (text/audio/video, frozen encoders) -> federated runs F and I in parallel -> analysis.
set -euo pipefail
source ~/kltn-venv/bin/activate
cd /mnt/d/KLTN/MER_Full
mkdir -p logs
if [ ! -f ../data/meld_emb.npz ]; then
  python -u prepare_meld.py ../data/meld/MELD.Raw ../data/meld_emb.npz > logs/prepare_meld.log 2>&1
fi
pids=()
for s in F I; do
  python -u e10.py --scenario "$s" --data ../data/meld_emb.npz > "logs/e10_$s.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
python analyze_e06.py results_e10 > logs/analyze_e10.log 2>&1
echo E10_DONE
