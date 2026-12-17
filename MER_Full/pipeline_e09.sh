#!/usr/bin/env bash
# E09 full run on both feature sets, then analysis. Needs crema_full_{hand,emb}.npz from pipeline.sh.
set -euo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi  # WSL venv; Colab uses system python
cd "$(dirname "$0")"
mkdir -p logs
python -u e09.py hand > logs/e09_hand.log 2>&1 & h=$!
python -u e09.py emb > logs/e09_emb.log 2>&1 & e=$!
wait "$h"; wait "$e"
python -u analyze_e09.py > logs/analyze_e09.log 2>&1
echo E09_DONE
