#!/usr/bin/env bash
# E06 sensitivity: Yin et al. coefficient step size and FedMSplit prox weight, scenario S2, 3 seeds.
set -euo pipefail
source ~/kltn-venv/bin/activate
cd /mnt/d/KLTN/MER_Full
pids=()
for e in 1 10 100 1000; do
  python -u e06.py --scenario S2 --methods yin --seeds 3 --eta_hat $e --tag _eta$e --out results_e06_sens > logs/e06s_eta$e.log 2>&1 & pids+=($!)
done
for l in 1 10; do
  python -u e06.py --scenario S2 --methods fedmsplit --seeds 3 --lam $l --tag _lam$l --out results_e06_sens > logs/e06s_lam$l.log 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo E06S_DONE
