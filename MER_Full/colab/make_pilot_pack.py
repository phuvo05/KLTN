"""Build a small pilot pack so the GPU pilot can run on Colab without uploading the full raw media.

The pack holds: the index files (manifests/), the raw clips of the pilot IDs only (raw/crema_raw/*.flv, raw/MELD.Raw/...
with the three CSVs), and pilot clean caches: same keys, shapes and dtypes as the clean npz, rows outside the pilot set
zeroed (compressed). The index JSON in the pack records the SHA-256 of these pilot caches (field pilot_pack=true), so
verify.py checks parity on the pilot rows against the original values. The private pack must stay in the user's own
storage (Drive/Colab runtime); it is not for sharing.
Usage: python colab/make_pilot_pack.py --config colab/gpu_config.json --out PACK_DIR [--set ...]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from colab import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--set', action='append', default=[])
    a = ap.parse_args()
    cfg = C.load_config(a.config, a.set)
    out = Path(a.out); (out / 'manifests').mkdir(parents=True, exist_ok=True)
    for ds in C.DATASETS:
        rows, _ = C.cohort(cfg, ds, 'pilot')
        keep = rows.clean_row.to_numpy()
        src = cfg['paths']['crema_clean' if ds == 'crema' else 'meld_clean']
        with np.load(src, allow_pickle=True) as z:
            arrs = {}
            for k in z.files:
                v = z[k]
                if v.dtype == object:
                    continue                      # MELD metadata: not needed by extract/verify (index holds it)
                if k in ('a_layers', 'b', 't', 'a', 'v'):
                    w = np.zeros_like(v); w[keep] = v[keep]; v = w
                arrs[k] = v
        dst = out / ('crema_full_emb.npz' if ds == 'crema' else 'meld_emb.npz')
        np.savez_compressed(dst, **arrs)
        shutil.copyfile(C.index_path(cfg, ds), out / 'manifests' / C.index_path(cfg, ds).name)
        idx = json.loads(C.index_path(cfg, ds).with_name(f'{ds}_index.json').read_text())
        idx.update(pilot_pack=True, original_clean_cache_sha256=idx['clean_cache_sha256'],
                   clean_cache_sha256=C.sha256_file(dst))
        C.write_json(out / 'manifests' / f'{ds}_index.json', idx)
        for rel in rows.source_relpath:
            if ds == 'crema':
                s = Path(cfg['paths']['crema_raw']) / rel; d = out / 'raw' / 'crema_raw' / rel
            else:
                s = Path(cfg['paths']['meld_root']) / rel; d = out / 'raw' / 'MELD.Raw' / rel
            d.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(s, d)
        if ds == 'meld':
            root = Path(cfg['paths']['meld_root'])
            for s in ('train', 'dev', 'test'):
                csv = next(root.rglob(f'{s}_sent_emo.csv'))
                shutil.copyfile(csv, out / 'raw' / 'MELD.Raw' / csv.name)
        print(ds, len(rows), 'pilot rows ->', dst.name, round(dst.stat().st_size / 2**20, 1), 'MB')


if __name__ == '__main__':
    main()
