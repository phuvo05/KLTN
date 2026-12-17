#!/usr/bin/env bash
# E10: MELD features (text/audio/video, frozen encoders) -> federated runs F and I in parallel -> analysis.
set -euo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi  # WSL venv; Colab uses system python
cd "$(dirname "$0")"
mkdir -p logs
if [ ! -f ${KLTN_DATA:-../data}/meld_emb.npz ]; then
  python -u prepare_meld.py ${KLTN_DATA:-../data}/meld/MELD.Raw ${KLTN_DATA:-../data}/meld_emb.npz > logs/prepare_meld.log 2>&1
fi
pids=()
for s in F I; do
  python -u e10.py --scenario "$s" --data ${KLTN_DATA:-../data}/meld_emb.npz > "logs/e10_$s.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
python analyze_e06.py results_e10 > logs/analyze_e10.log 2>&1
echo E10_DONE
