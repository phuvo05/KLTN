#!/usr/bin/env bash
# Smoke test: feature extraction on 12 already-downloaded clips.
set -euo pipefail
source ~/kltn-venv/bin/activate
rm -rf /tmp/smoke && mkdir -p /tmp/smoke
files=(/mnt/d/KLTN/data/crema_raw/*.flv)
cp "${files[@]:0:12}" /tmp/smoke/
cd /mnt/d/KLTN/MER_Full
python prepare_full.py hand /tmp/smoke /tmp/smoke_hand.npz
python prepare_full.py emb /tmp/smoke /tmp/smoke_emb.npz
python - <<'EOF'
import numpy as np
for f in ['/tmp/smoke_hand.npz', '/tmp/smoke_emb.npz']:
    d = np.load(f)
    print(f, {k: d[k].shape for k in d})
    print(d['y'], d['level'][:4])
EOF
