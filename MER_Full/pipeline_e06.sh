#!/usr/bin/env bash
# E06: FedMSplit and Yin et al. re-implementations, three scenarios in parallel.
set -euo pipefail
if [ -f ~/kltn-venv/bin/activate ]; then source ~/kltn-venv/bin/activate; fi  # WSL venv; Colab uses system python
cd "$(dirname "$0")"
mkdir -p logs
pids=()
for s in S1 S2 S3; do
  python -u e06.py --scenario "$s" > "logs/e06_$s.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo E06_DONE
