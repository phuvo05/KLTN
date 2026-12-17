"""Analyse E11: early stopping and adaptive mixing p = alpha p_local + (1 - alpha) p_A.

Alpha rules (chosen on each client's validation split, own modality state, grid 0, .1, ..., 1):
  c  per client;  g  one alpha per dataset/scenario/seed (pooled validation);
  s  shrunk: (n_val alpha_c + N0 alpha_g) / (n_val + N0), N0 = 20 fixed a priori;
  cs per client and per test state (validation data seen in that state).
Variants: '<m>' early-stopped, '<m>_last' last round, '<A>+local_<rule>' mixtures (A early-stopped, local early-stopped).
Outputs results_e11/{summary,contrasts,alphas}.csv.
"""
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

R = Path('results_e11'); GRID = np.linspace(0, 1, 11); N0 = 20
FED = ['fedavg', 'fedmsplit', 'yin', 'ours']


def bri(p, y):
    return ((p - np.eye(p.shape[1])[y]) ** 2).sum(1)


recs = [r for f in sorted(R.glob('*_*.pkl')) for r in pd.read_pickle(f)]
by = defaultdict(dict)
for r in recs:
    by[(r['dataset'], r['scenario'], r['seed'], r['client'])][r['method']] = r

# validation Brier of each mixture weight, per client and state
alpha_rows, rows, preds = [], [], []
val = {}
for key, ms in by.items():
    if 'local' not in ms:
        continue
    L = ms['local']
    for A in FED:
        if A not in ms:
            continue
        for s in L['es']:
            pvl, pvA = L['es'][s][0], ms[A]['es'][s][0]
            val[key + (A, s)] = np.array([bri(a * pvl + (1 - a) * pvA, L['yv']).sum() for a in GRID])

glob = defaultdict(lambda: 0)
for (ds, sc, seed, cl, A, s), v in val.items():
    if s == 'own':
        glob[(ds, sc, seed, A)] = glob[(ds, sc, seed, A)] + v
alpha_g = {k: GRID[np.argmin(v)] for k, v in glob.items()}

for key, ms in by.items():
    ds, sc, seed, cl = key
    L = ms.get('local')
    for m, r in ms.items():
        for s, (pv, pt) in r['es'].items():
            rows.append((ds, sc, seed, cl, s, m, bri(pt, r['yt']).mean(), (pt.argmax(1) == r['yt']).mean()))
            preds.append((ds, sc, seed, s, m, r['yt'], pt.argmax(1)))
            pl = r['final'][s][1]
            rows.append((ds, sc, seed, cl, s, m + '_last', bri(pl, r['yt']).mean(), (pl.argmax(1) == r['yt']).mean()))
            preds.append((ds, sc, seed, s, m + '_last', r['yt'], pl.argmax(1)))
        if L is None or m not in FED:
            continue
        ac = GRID[np.argmin(val[key + (m, 'own')])]; ag = alpha_g[(ds, sc, seed, m)]
        nv = len(L['yv']); as_ = (nv * ac + N0 * ag) / (nv + N0)
        alpha_rows.append((ds, sc, seed, cl, m, L['mods'], nv, ac, ag, as_))
        for s in r['es']:
            acs = GRID[np.argmin(val[key + (m, s)])]
            for rule, a in (('c', ac), ('g', ag), ('s', as_), ('cs', acs)):
                p = a * L['es'][s][1] + (1 - a) * r['es'][s][1]
                name = f'{m}+local_{rule}'
                rows.append((ds, sc, seed, cl, s, name, bri(p, r['yt']).mean(), (p.argmax(1) == r['yt']).mean()))
                preds.append((ds, sc, seed, s, name, r['yt'], p.argmax(1)))

df = pd.DataFrame(rows, columns=['dataset', 'scenario', 'seed', 'client', 'state', 'variant', 'brier', 'acc'])
wf = defaultdict(list)
for ds, sc, seed, s, v, y, p in preds:
    wf[(ds, sc, seed, s, v)].append((y, p))
wf1 = pd.DataFrame([(ds, sc, seed, s, v, f1_score(np.concatenate([a for a, _ in l]), np.concatenate([b for _, b in l]),
                                                   average='weighted'))
                    for (ds, sc, seed, s, v), l in wf.items()],
                   columns=['dataset', 'scenario', 'seed', 'state', 'variant', 'wf1'])
summ = (df.groupby(['dataset', 'scenario', 'state', 'variant'])[['brier', 'acc']].mean()
        .join(wf1.groupby(['dataset', 'scenario', 'state', 'variant'])['wf1'].mean())
        .join(df.groupby(['dataset', 'scenario', 'state', 'variant'])['client'].nunique().rename('n_clients'))
        .reset_index())
summ.to_csv(R / 'summary.csv', index=False)
al = pd.DataFrame(alpha_rows, columns=['dataset', 'scenario', 'seed', 'client', 'method', 'mods', 'n_val',
                                       'alpha_c', 'alpha_g', 'alpha_s'])
al.to_csv(R / 'alphas.csv', index=False)

PAIRS = [('ours+local_c', 'ours'), ('ours+local_c', 'local'), ('ours+local_c', 'yin'), ('ours+local_g', 'ours'),
         ('ours+local_g', 'local'), ('ours+local_s', 'ours+local_c'), ('ours+local_cs', 'ours+local_c'),
         ('ours+local_g', 'yin+local_g'), ('yin+local_c', 'yin'), ('fedavg+local_c', 'fedavg'),
         ('ours', 'ours_last'), ('local', 'local_last'), ('yin', 'yin_last'), ('ours', 'yin'), ('ours', 'local')]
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
con.to_csv(R / 'contrasts.csv', index=False)

pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
main = ['local', 'local_last', 'fedavg', 'fedmsplit', 'yin', 'yin_last', 'ours', 'ours_last',
        'ours+local_c', 'ours+local_g', 'ours+local_s', 'ours+local_cs', 'yin+local_c', 'yin+local_g',
        'fedavg+local_c']
for (ds, sc), g in summ.groupby(['dataset', 'scenario']):
    print(f'\n== {ds} {sc} ==')
    print(g[g.variant.isin(main)].pivot(index='variant', columns='state', values='brier').reindex(main).round(4))
    print('wF1 / acc own:')
    print(g[(g.state == 'own') & g.variant.isin(main)].set_index('variant')[['acc', 'wf1']].reindex(main).round(4))
print('\n== alpha (ours) ==')
print(al[al.method == 'ours'].groupby(['dataset', 'scenario'])[['n_val', 'alpha_c', 'alpha_g', 'alpha_s']].mean().round(3))
print(al[al.method == 'ours'].groupby(['dataset', 'scenario', 'mods'])['alpha_c'].mean().round(3))
br = pd.DataFrame([(r['dataset'], r['scenario'], r['method'], r['best_round']) for r in recs],
                  columns=['dataset', 'scenario', 'method', 'best_round'])
print('\n== median best round ==')
print(br.groupby(['dataset', 'scenario', 'method']).best_round.median().unstack())
print('\n== contrasts ==')
print(con.round(4).to_string(index=False))
