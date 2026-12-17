"""Protocol v2 data loader: same clients, modality sets, class subsets, validation split and test set as v1
(e06.setup / e10.setup + e11.get, with the same RNG streams), but feature standardisation is fitted only on
  * fitting samples (validation and test samples excluded), and
  * clients that actually observe the modality (a client without m contributes nothing to m's statistics),
then applied to fit, validation and test features (clip to [-4, 4] as in v1). The MELD training-only pooled client
('_rest') holds every modality and contributes its fitting samples.

v1 issues fixed here: e06.standardise and e10.setup fitted mean/std on every non-test sample of every client,
including the later validation split and the features of modalities a client does not hold.

get_v2(dataset, scenario, seed, d) returns exactly what e11.get returns; it also records per-modality statistics
in STATS_LOG (source: number of fitting samples, number of contributing clients).
"""
import numpy as np

import e06
import e10

VAL_FRAC = .2
STATS_LOG = []


def _crema_raw(d, scenario, seed):
    rng = np.random.default_rng(1000 + seed)
    sids = np.unique(d['sid']); test = np.isin(d['phrase'], e06.TEST) & (d['level'] == 'XX')
    order = rng.permutation(len(sids))
    kinds = {}
    for r, k in enumerate(order):
        kinds[sids[k]] = ('a', 'v') if scenario == 'S1' or r % 3 == 0 else (('a',) if r % 3 == 1 else ('v',))
    classes = {s: (np.sort(rng.choice(6, 3, replace=False)) if scenario == 'S3' else np.arange(6)) for s in sids}
    raw = {'a': d['a'], 'v': d['b']}
    clients = []
    for s in sids:
        keep = (d['sid'] == s) & np.isin(d['y'], classes[s])
        tr, te = np.flatnonzero(keep & ~test), np.flatnonzero(keep & test)
        clients.append(dict(id=s, mods=kinds[s], tr=tr, te=te, y=d['y'][tr], yt=d['y'][te]))
    return clients, raw, ('a', 'v'), 6


def _meld_raw(d, scenario, seed):
    import pandas as pd
    rng = np.random.default_rng(1000 + seed)
    train = d['split'] == 'train'
    spk = np.array([f'{s}|{e}' if s in e10.MAIN else '_' for s, e in zip(d['speaker'], d['season'])])
    ntr = pd.Series(spk[train]).value_counts(); nte = pd.Series(spk[~train]).value_counts()
    chosen = [s for s in ntr.index if s != '_' and ntr[s] >= 30 and nte.get(s, 0) >= 10]
    groups = [(s, np.flatnonzero(train & (spk == s)), np.flatnonzero(~train & (spk == s))) for s in chosen]
    groups.append(('_rest', np.flatnonzero(train & ~np.isin(spk, chosen)), np.array([], int)))
    clients = []
    for s, tr, te in groups:
        if scenario == 'F' or s == '_rest':
            mods = e10.MODS
        else:
            while True:
                keep = rng.random(3) < .5
                if keep.any():
                    break
            mods = tuple(m for m, k in zip(e10.MODS, keep) if k)
        clients.append(dict(id=s, mods=mods, tr=tr, te=te, y=d['y'][tr], yt=d['y'][te]))
    return clients, {m: d[m] for m in e10.MODS}, e10.MODS, 7


def get_v2(dataset, scenario, seed, d):
    if dataset == 'crema':
        clients, raw, mods_all, C = _crema_raw(d, scenario, seed); D = e06
        states = lambda c: {'own': c['mods'], **({'miss_v': ('a',)} if len(c['mods']) == 2 else {})}  # noqa: E731
    else:
        clients, raw, mods_all, C = _meld_raw(d, scenario, seed); D = e10
        states = lambda c: ({k: (c['mods'] if v is None else v) for k, v in e10.STATES.items()}  # noqa: E731
                            if len(c['mods']) == 3 else {'own': c['mods']})
    rng = np.random.default_rng(2000 + seed)                 # identical validation split to e11.get
    for c in clients:
        n = len(c['y']); idx = rng.permutation(n)
        nv = int(round(VAL_FRAC * n)) if len(c['yt']) else 0
        c['vi'], c['fi'] = c['tr'][idx[:nv]], c['tr'][idx[nv:]]
        c['yv'], c['y'] = c['y'][idx[:nv]], c['y'][idx[nv:]]
    stats = {}
    for m in mods_all:
        rows = np.concatenate([c['fi'] for c in clients if m in c['mods']])
        z = raw[m][rows].astype(np.float64)
        stats[m] = (z.mean(0), np.maximum(z.std(0), 1e-6))
        STATS_LOG.append(dict(dataset=dataset, scenario=scenario, seed=seed, mod=m, n_fit_samples=len(rows),
                              n_clients=sum(m in c['mods'] for c in clients)))
    std = lambda m, ix: np.clip((raw[m][ix] - stats[m][0]) / stats[m][1], -4, 4)  # noqa: E731
    out = []
    for c in clients:
        out.append(dict(id=c['id'], mods=c['mods'], x={m: std(m, c['fi']) for m in mods_all}, y=c['y'],
                        xv={m: std(m, c['vi']) for m in mods_all}, yv=c['yv'],
                        xt={m: std(m, c['te']) for m in mods_all}, yt=c['yt'], states=states(c),
                        idx=dict(fit=c['fi'], val=c['vi'], test=c['te'])))
    dims = {m: raw[m].shape[1] for m in mods_all}
    return D, mods_all, C, out, dims
