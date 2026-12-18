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


def crema_manifest_from_lfs(repo_url, out, work):
    """Rebuild crema_full_manifest.txt (<sha256>  <size>  <name>) from the Git LFS pointer files of the public CREMA-D
    repository, without downloading any media (same source fetch_full.py downloads from)."""
    clone = Path(work) / 'crema_ptr'
    if not (clone / 'VideoFlash').exists():
        _sh(f'GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 "{repo_url}" "{clone}"')
    lines = []
    for f in sorted((clone / 'VideoFlash').glob('*.flv')):
        txt = f.read_text(errors='replace').split('\n')
        oid = next(x.split(':', 1)[1] for x in txt if x.startswith('oid sha256:'))
        size = next(x.split()[1] for x in txt if x.startswith('size '))
        lines.append(f'{oid}  {size}  {f.name}')
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text('\n'.join(lines) + '\n')
    print(len(lines), 'clips in manifest', out)
    return len(lines)


def _download(url, dest, size=None, sha=None):
    """Resumable download to dest (.part, then rename) with size and optional SHA-256 check."""
    dest = Path(dest); part = dest.with_name(dest.name + '.part'); dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return dest
    _sh(f'curl -fL --retry 5 --retry-delay 5 -C - -o "{part}" "{url}"')
    got = part.stat().st_size
    if size is not None and got != size:
        raise IOError(f'{dest.name}: {got} bytes, expected {size}')
    if sha and C.sha256_file(part) != sha:
        raise IOError(f'{dest.name}: SHA-256 mismatch')
    part.replace(dest)
    return dest


def stage(cfg, dataset):
    """Order of preference: inputs already on the runtime disk; archives on Drive; download from the public source
    (cfg['sources']), then keep a copy on Drive when cfg['persist_raw_to_drive'] so later sessions skip the download."""
    p = cfg['paths']; drive = Path(p['raw_drive']); src = cfg.get('sources', {})
    persist = cfg.get('persist_raw_to_drive', True)
    if all(v['ok'] for v in check(cfg, dataset).values()):
        return check(cfg, dataset)
    if dataset == 'crema':
        raw = Path(p['crema_raw']); raw.mkdir(parents=True, exist_ok=True)
        tars = [t for t in (drive / 'crema_raw.tar', drive / 'crema_raw.tar.gz') if t.exists()]
        if tars:
            _sh(f'tar xf "{tars[0]}" -C "{raw}" --strip-components=1')
        else:
            man = Path(p['crema_manifest'])
            if not man.exists():
                if not src.get('crema_repo'):
                    print('BLOCKED: no crema_raw.tar, no manifest and no sources.crema_repo'); return check(cfg, dataset)
                crema_manifest_from_lfs(src['crema_repo'], man, p['work'])
            _sh(f'cd "{C.MER}" && python fetch_full.py "{man}" "{raw}"')       # SHA-256 + size per clip
            if persist:
                drive.mkdir(parents=True, exist_ok=True)
                _sh(f'tar cf "{drive}/crema_raw.tar.part" -C "{raw.parent}" "{raw.name}" '
                    f'&& mv "{drive}/crema_raw.tar.part" "{drive}/crema_raw.tar"')
    else:
        work = Path(p['meld_root']).parent; work.mkdir(parents=True, exist_ok=True)
        tgz = drive / 'MELD.Raw.tar.gz'
        if not tgz.exists():
            if not src.get('meld_url'):
                print('BLOCKED: no MELD.Raw.tar.gz in', drive, 'and no sources.meld_url'); return check(cfg, dataset)
            local = _download(src['meld_url'], work / 'MELD.Raw.tar.gz', src.get('meld_bytes'), src.get('meld_sha256'))
            if persist:
                drive.mkdir(parents=True, exist_ok=True)
                _sh(f'cp "{local}" "{drive}/MELD.Raw.tar.gz.part" && mv "{drive}/MELD.Raw.tar.gz.part" "{tgz}"')
        else:
            local = tgz
        _sh(f'tar xzf "{local}" -C "{work}"')
        root = Path(p['meld_root'])
        for s in ('dev', 'test', 'train'):
            if (root / f'{s}.tar.gz').exists():
                _sh(f'cd "{root}" && tar xzf {s}.tar.gz && rm -f {s}.tar.gz')
        if local != tgz:
            Path(local).unlink(missing_ok=True)                               # runtime copy only, Drive copy kept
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
