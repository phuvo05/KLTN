"""G00: build the private sample index of one dataset and check it row by row against the clean cache.

CREMA-D : sample_id = clip stem (the clean key `name`), clean_row = position in crema_full_emb.npz. Paths are the sorted
          *.flv minus prepare_full.EXCLUDE (same rule as prepare_full.py); the index must reproduce `name` exactly.
MELD    : sample_id = split/Dialogue_ID/Utterance_ID from the original CSVs. Rows come from prepare_meld.table(root) (same
          order as the clean cache), clips without video are dropped, then the clips listed in the cache's `failed` are
          dropped; the remaining rows must match y, split, speaker, dialogue and season of meld_emb.npz one by one.
          Rows that are not in the clean cache stay in the index with clean_row = -1 and the reason in decode_status.
Writes <manifests>/<dataset>_samples.csv (private: sample IDs, no absolute paths) and <dataset>_index.json.
Usage: python colab/build_index.py --config colab/gpu_config.json --dataset crema [--hash-sources]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from colab import common as C  # noqa: E402


def crema(cfg, hash_sources):
    import e06
    import prepare_full as P
    raw = Path(cfg['paths']['crema_raw'])
    paths = sorted(p for p in raw.glob('*.flv') if p.stem not in P.EXCLUDE)
    with np.load(cfg['paths']['crema_clean'], allow_pickle=False) as z:
        clean = {k: z[k] for k in ('name', 'sid', 'phrase', 'y', 'level')}
    problems = []
    if len(paths) != len(clean['name']):
        problems.append(f'{len(paths)} raw clips vs {len(clean["name"])} clean rows')
    manifest = {}
    mpath = cfg['paths'].get('crema_manifest')
    if mpath and Path(mpath).exists():
        for line in Path(mpath).read_text().splitlines():
            if line.strip():
                sha, size, name = line.split()
                manifest[Path(name).stem] = (sha, int(size))
    rows = []
    names = [p.stem for p in paths]
    for i, p in enumerate(paths):
        sha, size = manifest.get(p.stem, (None, None))
        real = p.stat().st_size
        if hash_sources:
            sha_real = C.sha256_file(p)
            if sha and sha_real != sha:
                problems.append(f'{p.name}: sha256 differs from manifest')
            sha, how = sha_real, 'computed'
        else:
            how = 'manifest' if sha else 'none'
            if size is not None and size != real:
                problems.append(f'{p.name}: size {real} != manifest {size}')
        parts = p.stem.split('_')
        rows.append(dict(sample_id=p.stem, clean_row=i, split='test' if parts[1] in e06.TEST and parts[3] == 'XX' else 'train',
                         client=parts[0], y=P.EMOTIONS.index(parts[2]), decode_status='ok', source_relpath=p.name,
                         source_bytes=real, source_sha256=sha or '', source_hash_from=how))
    df = pd.DataFrame(rows)
    n = min(len(df), len(clean['name']))
    mism = {k: int((np.asarray(v[:n]) != np.asarray(ref[:n])).sum()) for k, v, ref in [
        ('name', np.array(names), clean['name']), ('sid', df.client.astype(int).to_numpy(), clean['sid']),
        ('y', df.y.to_numpy(), clean['y'])]}
    problems += [f'{k}: {v} rows differ from clean cache' for k, v in mism.items() if v]
    excluded = [dict(sample_id=s, reason='prepare_full.EXCLUDE (defective source)') for s in sorted(P.EXCLUDE)]
    return df, problems, excluded


def meld(cfg, hash_sources):
    import prepare_meld as M
    root = Path(cfg['paths']['meld_root'])
    tab = M.table(root)                                        # same rows and order as the clean extraction
    utt = []
    dirs = {'train': 'train_splits', 'dev': 'dev_splits_complete', 'test': 'output_repeated_splits_test'}
    for split in dirs:                                         # table() walks the CSVs in this order
        t = pd.read_csv(next(root.rglob(f'{split}_sent_emo.csv')))
        utt += [(split, int(r.Dialogue_ID), int(r.Utterance_ID)) for r in t.itertuples()]
    assert len(utt) == len(tab)
    tab['sample_id'] = [f'{s}/{d}/{u}' for s, d, u in utt]
    with np.load(cfg['paths']['meld_clean'], allow_pickle=True) as z:   # legacy cache stores object arrays
        clean = {k: z[k] for k in ('y', 'split', 'speaker', 'dialogue', 'season', 'failed')}
    failed = {Path(str(f)).parent.name + '/' + Path(str(f)).stem for f in clean['failed']}
    status, rel = [], []
    for p in tab.path:
        if p is None or (isinstance(p, float) and np.isnan(p)):
            status.append('no_video_file'); rel.append('')
        else:
            p = Path(p); key = p.parent.name + '/' + p.stem
            status.append('decode_failed_in_clean' if key in failed else 'ok'); rel.append(p.relative_to(root).as_posix())
    tab['decode_status'] = status; tab['source_relpath'] = rel
    ok = tab.decode_status == 'ok'
    tab['clean_row'] = -1
    tab.loc[ok, 'clean_row'] = np.arange(ok.sum())
    problems = []
    if tab.sample_id.duplicated().any():
        problems.append(f'{int(tab.sample_id.duplicated().sum())} duplicate sample_id')
    if (tab.decode_status == 'decode_failed_in_clean').sum() != len(clean['failed']):
        problems.append('not every clean `failed` path was found in the table')
    k = tab[ok]
    if len(k) != len(clean['y']):
        problems.append(f'{len(k)} eligible rows vs {len(clean["y"])} clean rows')
    else:
        for col, ref in [('y', clean['y']), ('split', clean['split']), ('speaker', clean['speaker']),
                         ('dialogue', clean['dialogue']), ('season', clean['season'])]:
            bad = int((k[col].astype(str).to_numpy() != np.asarray(ref).astype(str)).sum())
            if bad:
                problems.append(f'{col}: {bad} rows differ from clean cache')
    sizes, shas = [], []
    for r in rel:
        p = root / r if r else None
        sizes.append(p.stat().st_size if p is not None and p.exists() else -1)
        shas.append(C.sha256_file(p) if hash_sources and p is not None and p.exists() else '')
    df = pd.DataFrame(dict(sample_id=tab.sample_id, clean_row=tab.clean_row, split=tab.split,
                           client=[f'{s}|{e}' for s, e in zip(tab.speaker, tab.season)], y=tab.y,
                           decode_status=tab.decode_status, source_relpath=tab.source_relpath, source_bytes=sizes,
                           source_sha256=shas, source_hash_from='computed' if hash_sources else 'none',
                           speaker=tab.speaker, season=tab.season, dialogue=tab.dialogue))
    excluded = [dict(sample_id=r.sample_id, reason=r.decode_status) for r in df.itertuples() if r.clean_row < 0]
    return df, problems, excluded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True); ap.add_argument('--dataset', choices=C.DATASETS, required=True)
    ap.add_argument('--hash-sources', action='store_true', help='SHA-256 of every raw file (slow on Drive)')
    ap.add_argument('--set', action='append', default=[], help='override config entry, e.g. paths.work=/tmp/w')
    a = ap.parse_args()
    cfg = C.load_config(a.config, a.set)
    df, problems, excluded = (crema if a.dataset == 'crema' else meld)(cfg, a.hash_sources)
    out = C.index_path(cfg, a.dataset); out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    clean_key = 'crema_clean' if a.dataset == 'crema' else 'meld_clean'
    summary = dict(dataset=a.dataset, time=C.now(), git_sha=C.git_sha(), n_rows=len(df),
                   n_eligible=int((df.clean_row >= 0).sum()), n_excluded=len(excluded), excluded=excluded,
                   n_clients=int(df[df.clean_row >= 0].client.nunique()),
                   split_counts=df[df.clean_row >= 0].split.value_counts().to_dict(),
                   clean_cache_sha256=C.sha256_file(cfg['paths'][clean_key]), problems=problems,
                   status='PASS' if not problems else 'FAIL', samples_csv=out.name)
    C.write_json(out.with_name(f'{a.dataset}_index.json'), summary)
    print({k: v for k, v in summary.items() if k != 'excluded'})
    sys.exit(0 if not problems else 1)


if __name__ == '__main__':
    main()
