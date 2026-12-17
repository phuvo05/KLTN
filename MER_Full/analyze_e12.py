"""Analyse E12 against the E11 baselines (same clients, same fit/val/test split, same early stopping).
T for each E12 variant is chosen per dataset/scenario by the mean early-stopped validation Brier (own state), so no
test data is used for selection. Also mixes each method with local (alpha per client on validation, as E11 'c').
Outputs results_e12/{summary,contrasts,tsel}.csv.
"""
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

GRID = np.linspace(0, 1, 11)


def bri(p, y):
    return ((p - np.eye(p.shape[1])[y]) ** 2).sum(1)


base = [r for f in sorted(Path('results_e11').glob('*_*.pkl')) for r in pd.read_pickle(f)]
new = [r for f in sorted(Path('results_e12').glob('*_*.pkl')) for r in pd.read_pickle(f)]

# T selection on validation
v = pd.DataFrame([(r['dataset'], r['scenario'], r['method'], bri(r['es']['own'][0], r['yv']).mean()) for r in new],
                 columns=['dataset', 'scenario', 'method', 'val'])
v['variant'] = v.method.str.rsplit('_T', n=1).str[0]
tv = v.groupby(['dataset', 'scenario', 'variant', 'method']).val.mean().reset_index()
tsel = tv.loc[tv.groupby(['dataset', 'scenario', 'variant']).val.idxmin()]
tv.to_csv('results_e12/tsel.csv', index=False)
chosen = {(a, b, m): var for a, b, var, m in tsel[['dataset', 'scenario', 'variant', 'method']].itertuples(index=False)}

by = defaultdict(dict)
for r in base:
    by[(r['dataset'], r['scenario'], r['seed'], r['client'])][r['method']] = r
for r in new:
    key = (r['dataset'], r['scenario'], r['method'])
    if key in chosen:
        by[(r['dataset'], r['scenario'], r['seed'], r['client'])][chosen[key]] = r
    if r['method'].endswith('_T0'):                      # single best donor, reported separately as well
        by[(r['dataset'], r['scenario'], r['seed'], r['client'])][r['method'][:-3] + '_top1'] = r

# Mixing with local: '+local' = alpha per client (E11 'c'); '+local_s' = alpha shrunk to the pooled alpha
# (E11 's': (n_val alpha_c + N0 alpha_g) / (n_val + N0), N0 = 20).
N0 = 20
vcurve, alpha_c = {}, {}
glob = defaultdict(lambda: 0)
for (ds, sc, seed, cl), ms in by.items():
    L = ms.get('local')
    if L is None:
        continue
    for m, r in ms.items():
        if m == 'local':
            continue
        v = np.array([bri(g * L['es']['own'][0] + (1 - g) * r['es']['own'][0], r['yv']).sum() for g in GRID])
        alpha_c[(ds, sc, seed, cl, m)] = GRID[np.argmin(v)]
        glob[(ds, sc, seed, m)] = glob[(ds, sc, seed, m)] + v
alpha_g = {k: GRID[np.argmin(v)] for k, v in glob.items()}

rows, preds = [], []
for (ds, sc, seed, cl), ms in by.items():
    L = ms.get('local')
    for m, r in ms.items():
        for s, (pv, pt) in r['es'].items():
            rows.append((ds, sc, seed, cl, s, m, bri(pt, r['yt']).mean(), (pt.argmax(1) == r['yt']).mean()))
            preds.append((ds, sc, seed, s, m, r['yt'], pt.argmax(1)))
        if L is None or m == 'local':
            continue
        ac = alpha_c[(ds, sc, seed, cl, m)]; nv = len(r['yv'])
        as_ = (nv * ac + N0 * alpha_g[(ds, sc, seed, m)]) / (nv + N0)
        for suf, a in (('+local', ac), ('+local_s', as_)):
            for s in r['es']:
                p = a * L['es'][s][1] + (1 - a) * r['es'][s][1]
                rows.append((ds, sc, seed, cl, s, m + suf, bri(p, r['yt']).mean(), (p.argmax(1) == r['yt']).mean()))
                preds.append((ds, sc, seed, s, m + suf, r['yt'], p.argmax(1)))

df = pd.DataFrame(rows, columns=['dataset', 'scenario', 'seed', 'client', 'state', 'variant', 'brier', 'acc'])
# Compare like with like. Standard summary.csv retains historical observation weights.
if 'raw_ns' in set(df.variant):
    keys = ['dataset','scenario','client','seed','state']
    x = df[df.variant.isin(['raw','raw_ns','raw+local_s','raw_ns+local_s'])]
    wide = x.pivot(index=keys, columns='variant', values='brier')
    if wide.isna().any().any() or len(wide.columns) != 4:
        raise ValueError('Incomplete paired experiment: check seeds, scenarios and E11 files')
    for suffix in ('', '+local_s'):
        delta = wide['raw'+suffix] - wide['raw_ns'+suffix]
        if not np.allclose(delta[delta.index.get_level_values('state')=='own'], 0, atol=1e-10):
            raise ValueError('own must match at identical temperature, seeds and split')
    wide.to_csv('results_e12/paired_raw_ns.csv')
    wide.groupby(level=['dataset','scenario','client','state']).mean().groupby(
        level=['dataset','scenario','state']).mean().to_csv('results_e12/client_balanced.csv')
wf = defaultdict(list)
for ds, sc, seed, s, m, y, p in preds:
    wf[(ds, sc, seed, s, m)].append((y, p))
wf1 = pd.DataFrame([k + (f1_score(np.concatenate([a for a, _ in l]), np.concatenate([b for _, b in l]),
                                  average='weighted'),) for k, l in wf.items()],
                   columns=['dataset', 'scenario', 'seed', 'state', 'variant', 'wf1'])
idx = ['dataset', 'scenario', 'state', 'variant']
summ = df.groupby(idx)[['brier', 'acc']].mean().join(wf1.groupby(idx).wf1.mean()).reset_index()
summ.to_csv('results_e12/summary.csv', index=False)

PAIRS = [('raw', 'raw_ns'), ('raw+local_s', 'raw_ns+local_s'),
         ('ceb', 'ours'), ('ceb', 'yin'), ('ceb', 'local'), ('ceb', 'fedavg'), ('ceb', 'fedmsplit'),
         ('ceb', 'raw'), ('ceb', 'ceb_ns'), ('raw', 'ours'), ('ceb+local', 'ours+local'), ('ceb+local', 'ceb'),
         ('ceb+local', 'local'), ('ceb+local', 'yin+local'),
         ('donor', 'ceb'), ('donor', 'raw'), ('donor', 'ours'), ('raw_top1', 'raw'),
         ('raw+local_s', 'raw+local'), ('raw+local_s', 'ours+local_s'), ('raw+local_s', 'local'),
         ('raw+local_s', 'fedmsplit'), ('raw+local_s', 'yin'), ('donor+local_s', 'raw+local_s'),
         ('raw+local_s', 'yin+local_s'), ('yin+local_s', 'ours+local_s')]
rng = np.random.default_rng(0); out = []
for (ds, sc, s), g in df.groupby(['dataset', 'scenario', 'state']):
    piv = g.pivot_table(index=['client', 'seed'], columns='variant', values='brier').groupby('client').mean()
    for a, b in PAIRS:
        if a not in piv or b not in piv:
            continue
        dlt = (piv[a] - piv[b]).dropna().to_numpy(); k = len(dlt)
        boot = dlt[rng.integers(k, size=(10000, k))].mean(1)
        perm = (rng.choice([-1, 1], size=(10000, k)) * dlt).mean(1)
        out.append((ds, sc, s, a, b, k, dlt.mean(), *np.percentile(boot, [2.5, 97.5]),
                    (np.abs(perm) >= abs(dlt.mean())).mean()))
con = pd.DataFrame(out, columns=['dataset', 'scenario', 'state', 'a', 'b', 'n_clients', 'diff', 'lo', 'hi', 'p'])
con.to_csv('results_e12/contrasts.csv', index=False)

pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
order = ['local', 'fedavg', 'fedmsplit', 'yin', 'ours', 'raw', 'raw_ns', 'raw_top1', 'ceb_ns', 'ceb', 'donor',
         'yin+local', 'ours+local', 'ceb+local', 'ours+local_s', 'raw+local_s', 'raw_ns+local_s', 'donor+local_s', 'yin+local_s']
print('== T chosen on validation ==')
print(tsel.to_string(index=False))
for (ds, sc), g in summ.groupby(['dataset', 'scenario']):
    print(f'\n== {ds} {sc}: Brier (early-stopped) ==')
    print(g.pivot(index='variant', columns='state', values='brier').reindex(order).round(4))
    print(g[g.state == 'own'].set_index('variant')[['acc', 'wf1']].reindex(order).round(4).T)
print('\n== contrasts ==')
print(con.round(4).to_string(index=False))
