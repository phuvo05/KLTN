"""G00 input check and staging of raw media to the runtime disk (Colab: /content/kltn_work).

check(cfg, dataset) reports, per modality, whether the clean cache and the raw inputs are present.
stage(cfg, dataset) copies raw media from Drive to the work disk when missing:
  CREMA-D : <raw_drive>/crema_raw.tar (or .tar.gz) -> <crema_raw>; otherwise, with <crema_manifest>, downloads the public
            CREMA-D VideoFlash clips with fetch_full.py (SHA-256 and size verified per file).
  MELD    : <raw_drive>/MELD.Raw.tar.gz -> <work>/, then the inner train/dev/test archives as extract_meld.sh does.
Nothing is uploaded anywhere; nothing is written to the clean caches.
Usage: python colab/stage.py --config colab/gpu_config.json --dataset crema [--stage]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from colab import common as C  # noqa: E402

N_CREMA_RAW = 7442   # 7440 used + 2 excluded defective clips


def check(cfg, dataset):
    p = cfg['paths']; out = {}
    if dataset == 'crema':
        raw = Path(p['crema_raw']); n = len(list(raw.glob('*.flv'))) if raw.exists() else 0
        clean = Path(p['crema_clean']).exists()
        for m in ('a', 'v'):
            out[m] = dict(clean_cache=clean, raw_clips=n, ok=clean and n >= N_CREMA_RAW - 2)
    else:
        root = Path(p['meld_root']); clean = Path(p['meld_clean']).exists()
        csvs = all(any(root.rglob(f'{s}_sent_emo.csv')) for s in ('train', 'dev', 'test')) if root.exists() else False
        n = sum(1 for _ in root.rglob('dia*_utt*.mp4')) if root.exists() else 0
        out['t'] = dict(clean_cache=clean, csv=csvs, ok=clean and csvs)
        for m in ('a', 'v'):
            out[m] = dict(clean_cache=clean, csv=csvs, mp4=n, ok=clean and csvs and n > 13000)
    return out


def _sh(cmd):
    print('+', cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def stage(cfg, dataset):
    p = cfg['paths']; drive = Path(p['raw_drive'])
    if all(v['ok'] for v in check(cfg, dataset).values()):
        return check(cfg, dataset)
    if dataset == 'crema':
        raw = Path(p['crema_raw']); raw.mkdir(parents=True, exist_ok=True)
        tars = [t for t in (drive / 'crema_raw.tar', drive / 'crema_raw.tar.gz') if t.exists()]
        if tars:
            _sh(f'tar xf "{tars[0]}" -C "{raw}" --strip-components=1')
        elif Path(p['crema_manifest']).exists():
            _sh(f'cd "{C.MER}" && python fetch_full.py "{p["crema_manifest"]}" "{raw}"')
        else:
            print('BLOCKED: no crema_raw.tar and no crema_full_manifest.txt in', drive)
    else:
        work = Path(p['meld_root']).parent; work.mkdir(parents=True, exist_ok=True)
        tgz = drive / 'MELD.Raw.tar.gz'
        if tgz.exists():
            _sh(f'tar xzf "{tgz}" -C "{work}"')
            root = Path(p['meld_root'])
            for s in ('dev', 'test', 'train'):
                if (root / f'{s}.tar.gz').exists():
                    _sh(f'cd "{root}" && tar xzf {s}.tar.gz && rm -f {s}.tar.gz')
        else:
            print('BLOCKED: no MELD.Raw.tar.gz in', drive)
    return check(cfg, dataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True); ap.add_argument('--dataset', choices=C.DATASETS, required=True)
    ap.add_argument('--stage', action='store_true'); ap.add_argument('--set', action='append', default=[])
    a = ap.parse_args()
    cfg = C.load_config(a.config, a.set)
    r = stage(cfg, a.dataset) if a.stage else check(cfg, a.dataset)
    print(json.dumps(r, indent=1))
    sys.exit(0 if all(v['ok'] for v in r.values()) else 2)


if __name__ == '__main__':
    main()
