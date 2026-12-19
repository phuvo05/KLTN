"""Local adapter for G02 shards (E18b): overlay one corrupted modality on the clean features, by sample ID.

The clean cache is read, never written. apply_overlay() returns a NEW dict d (same keys as e06.load('emb') / the MELD
npz) in which the rows of the requested split that the condition covers carry the corrupted feature. It is meant to be
applied after the split is fixed and before any feature statistics are fitted: with split='test' only protocol test rows
change (CREMA-D: test phrases at level XX; MELD: dev+test), so protocol v2 fits exactly the same mean/std on clean
fitting rows and applies them to the noisy test rows, as docs/COLAB_GPU_PLAN.md section 4 requires.

    d = load_corruption.load_clean('crema')
    d2, rep = load_corruption.apply_overlay('crema', d, RUN_DIR, 'a', 'awgn', 10, samples_csv=CSV)
    D, mods, C, clients, dims = protocol.get_v2('crema', 'S1', seed, d2)

Every shard is checked against its manifest SHA-256, every sample_id against the private index (samples.csv) and, for
CREMA-D, against the clean `name` key. Invalid rows (decode failures) are never silently replaced: they raise unless
allow_invalid=True, in which case they keep the clean feature and are counted in the report.
CREMA-D audio is pooled exactly as run_full.load: mean of hidden layers 1..12 of the 13 stored layers.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MER = Path(__file__).resolve().parent.parent
if str(MER) not in sys.path:
    sys.path.insert(0, str(MER))

from colab import common as C  # noqa: E402
from colab import corrupt as K  # noqa: E402

KEY = {'crema': {'a': 'a', 'v': 'b'}, 'meld': {'t': 't', 'a': 'a', 'v': 'v'}}


def load_clean(dataset, meld=None, crema=None):
    if dataset == 'crema':
        path = crema or MER / 'crema_full_emb.npz'
        with np.load(path) as z:
            d = dict(z)
        d['a'] = d.pop('a_layers').astype(np.float32)[:, 1:].mean(1)   # = run_full.load('emb')
        return d
    path = meld or os.path.join(os.environ.get('KLTN_DATA', str(MER.parent / 'data')), 'meld_emb.npz')
    return dict(np.load(path, allow_pickle=True))


def test_mask(dataset, d):
    if dataset == 'crema':
        import e06
        return np.isin(d['phrase'], e06.TEST) & (d['level'] == 'XX')
    return d['split'] != 'train'


def read_shards(cdir):
    man = C.read_json(Path(cdir) / 'manifest.json')
    if man is None:
        raise FileNotFoundError(f'{cdir}/manifest.json')
    parts = []
    for part in sorted(man['shards']):
        e = man['shards'][part]; p = Path(cdir) / part
        if C.sha256_file(p) != e['sha256']:
            raise IOError(f'{p}: SHA-256 differs from manifest')
        with np.load(p, allow_pickle=False) as z:
            parts.append({k: z[k] for k in ('sample_id', 'clean_row', 'x', 'valid')})
    data = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    return man, data


def apply_overlay(dataset, d, run_root, mod, kind, sev, seed=42, samples_csv=None, split='test',
                  allow_invalid=False, require_complete=True):
    cdir = C.cond_dir(run_root, dataset, mod, kind, float(sev), seed)
    man, s = read_shards(cdir)
    if require_complete and not man.get('complete'):
        raise ValueError(f'{cdir}: condition not complete')
    rows = s['clean_row'].astype(np.int64); ids = s['sample_id'].astype(str)
    n = len(d['y'])
    if rows.min() < 0 or rows.max() >= n or len(np.unique(rows)) != len(rows):
        raise ValueError('clean_row out of range or duplicated')
    if samples_csv is not None:
        idx = pd.read_csv(samples_csv, dtype={'sample_id': str})
        idx = idx[idx.clean_row >= 0].set_index('clean_row').sample_id
        if len(idx) != n:
            raise ValueError(f'index has {len(idx)} eligible rows, clean cache {n}')
        if not (idx.loc[rows].to_numpy().astype(str) == ids).all():
            raise ValueError('sample_id does not match the index at clean_row')
    elif dataset == 'meld':
        raise ValueError('MELD needs samples_csv: the clean cache stores no utterance IDs')
    if dataset == 'crema' and not (d['name'][rows].astype(str) == ids).all():
        raise ValueError('sample_id does not match the clean `name` at clean_row')
    x = s['x'].astype(np.float32)
    if dataset == 'crema' and mod == 'a':
        x = x[:, 1:].mean(1)
    valid = s['valid'].astype(bool)
    if (~valid).any() and not allow_invalid:
        raise ValueError(f'{int((~valid).sum())} invalid rows in {cdir}')
    target = test_mask(dataset, d) if split == 'test' else np.ones(n, bool)
    use = target[rows] & valid
    key = KEY[dataset][mod]
    out = dict(d)
    out[key] = d[key].copy()
    if out[key].shape[1:] != x.shape[1:]:
        raise ValueError(f'feature shape {x.shape[1:]} vs clean {out[key].shape[1:]}')
    out[key][rows[use]] = x[use].astype(out[key].dtype)
    covered = np.zeros(n, bool); covered[rows] = True
    rep = dict(condition=K.condition_name(mod, kind, float(sev)), seed=seed, split=split, n_shard_rows=len(rows),
               n_replaced=int(use.sum()), n_invalid_kept_clean=int((target[rows] & ~valid).sum()),
               n_target_rows=int(target.sum()), n_target_not_covered=int((target & ~covered).sum()),
               cohort=man['key'].get('cohort'), encoder_revision=man['key'].get('encoder_revision'))
    return out, rep
