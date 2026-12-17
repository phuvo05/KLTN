"""E06/E10 analysis: curves per method and paired client-level contrasts at the last round.
Usage: python analyze_e06.py results_e06   |   python analyze_e06.py results_e10
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def stats(diff, rng):
    boot = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(1)
    perm = np.abs((rng.choice([-1, 1], size=(10000, len(diff))) * diff).mean(1))
    return (*np.quantile(boot, [.025, .975]), (1 + (perm >= abs(diff.mean()) - 1e-12).sum()) / 10001)


root = Path(sys.argv[1])
d = pd.concat([pd.read_csv(f) for f in sorted(root.glob('curves_*.csv'))])
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
vals = [c for c in ['brier', 'acc', 'gate', 'gate_acc'] if c in d]
client = d.groupby(['scenario', 'state', 'method', 'round', 'client'])[vals].mean()
curve = client.groupby(['scenario', 'state', 'method', 'round']).mean().reset_index()
curve.to_csv(root / 'curves_mean.csv', index=False)
last = d['round'].max()
for v in ['brier', 'acc']:
    print(f'== {v}, client mean')
    print(curve.pivot_table(index=['scenario', 'state', 'round'], columns='method', values=v).round(4).to_string())
if 'gate' in d:
    print('== gate (choose modality subset on own training data), last round')
    print(curve[curve['round'] == last].pivot_table(index=['scenario', 'state'], columns='method',
                                                    values=['brier', 'gate']).round(4).to_string())
# By modality group (incongruent scenarios), last round, own state.
grp = d[(d['round'] == last) & (d.state == 'own')].groupby(['scenario', 'mods', 'method']).brier.mean()
print(grp.unstack('method').round(4).to_string())
rows = []
L = client.xs(last, level='round')['brier'].unstack('method')
for (scenario, state), part in L.groupby(level=['scenario', 'state']):
    rng = np.random.default_rng(3)
    pairs = [('ours', m) for m in ['local', 'fedavg', 'fedmsplit', 'yin']] + \
            [('fedmsplit', 'local'), ('yin', 'local'), ('yin', 'fedavg'), ('fedmsplit', 'fedavg')]
    for a, b in pairs:
        diff = (part[a] - part[b]).to_numpy()
        lo, hi, p = stats(diff, rng)
        rows.append(dict(scenario=scenario, state=state, A=a, B=b, delta=diff.mean(), lo=lo, hi=hi, p_perm=p,
                         lower=int((diff < -1e-9).sum()), higher=int((diff > 1e-9).sum())))
    if 'gate' in d:
        G = client.xs(last, level='round').loc[(scenario, state)]
        for m in ['fedavg', 'ours']:
            diff = (G.loc[m, 'gate'] - G.loc[m, 'brier']).to_numpy()
            lo, hi, p = stats(diff, rng)
            rows.append(dict(scenario=scenario, state=state, A=f'{m}+gate', B=m, delta=diff.mean(), lo=lo, hi=hi,
                             p_perm=p, lower=int((diff < -1e-9).sum()), higher=int((diff > 1e-9).sum())))
c = pd.DataFrame(rows); c.to_csv(root / 'contrasts.csv', index=False)
print(c.round(5).to_string(index=False))
