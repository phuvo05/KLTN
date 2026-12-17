"""Summaries and paired contrasts for E04 (hand) and E05 (emb).

Every quantity is first averaged over seeds per receiver; intervals are 10,000-draw percentile bootstrap over
receivers, p-values are 10,000-draw sign-flip permutation tests of the mean paired difference (two-sided).
Exploratory: no multiplicity correction.
"""
from pathlib import Path
import numpy as np
import pandas as pd

CONTRASTS = [('gate', 'base'), ('temp', 'base'), ('gate', 'temp'), ('soft', 'temp'), ('soft', 'gate'),
             ('context', 'pooled'), ('context12', 'pooled12'), ('context', 'base'), ('context', 'fedavg'),
             ('pooled', 'base'), ('flip_cross', 'flip_null'), ('gate_acc', 'base_acc'), ('context_acc', 'pooled_acc')]


def stats(diff, rng):
    boot = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(1)
    signs = rng.choice([-1, 1], size=(10000, len(diff)))
    perm = np.abs((signs * diff).mean(1))
    return (*np.quantile(boot, [.025, .975]), (1 + (perm >= abs(diff.mean()) - 1e-12).sum()) / 10001)


rows, contrasts = [], []
for kind in ('hand', 'emb'):
    path = Path('results') / kind / 'scores.csv'
    if not path.exists():
        continue
    d = pd.read_csv(path)
    assert not d.duplicated(['mode', 'seed', 'fold', 'person', 'state']).any()
    for (mode, state), g in d.groupby(['mode', 'state']):
        per = g.groupby('person').mean(numeric_only=True)
        row = dict(kind=kind, mode=mode, state=state, people=len(per), pairs=len(g))
        for key in ['base', 'base_acc', 'single', 'gate', 'gate_acc', 'temp', 'temp_acc', 'soft', 'fixed_half',
                    'static', 'pooled', 'context', 'context_acc', 'pooled_acc', 'context12', 'pooled12', 'fedavg',
                    'fedavg_acc', 'oracle', 'changed', 'tau', 'flip_null', 'flip_cross', 'same_state_flip',
                    'donor_regret', 'half_gain', 'choose_single', 'temp_T', 'harm']:
            row[key] = per[key].mean()
        rows.append(row)
        rng = np.random.default_rng(44)
        for a, b in CONTRASTS:
            diff = (g[a] - g[b]).groupby(g.person).mean().to_numpy()
            lo, hi, p = stats(diff, rng)
            contrasts.append(dict(kind=kind, mode=mode, state=state, A=a, B=b, valueA=g[a].mean(), valueB=g[b].mean(),
                                  delta=diff.mean(), lo=lo, hi=hi, p_perm=p, lower=int((diff < -1e-9).sum()),
                                  tie=int((abs(diff) <= 1e-9).sum()), higher=int((diff > 1e-9).sum())))
summary, con = pd.DataFrame(rows), pd.DataFrame(contrasts)
summary.to_csv('results/summary.csv', index=False)
con.to_csv('results/contrasts.csv', index=False)
pd.set_option('display.width', 250)
print(summary[summary['mode'] == 'partial'][['kind', 'state', 'people', 'base', 'base_acc', 'single', 'gate', 'temp', 'soft',
      'pooled', 'context', 'fedavg', 'changed', 'flip_null', 'flip_cross', 'tau']].round(4).to_string(index=False))
print(con[con['mode'] == 'partial'][['kind', 'state', 'A', 'B', 'delta', 'lo', 'hi', 'p_perm', 'lower', 'tie', 'higher']]
      .round(5).to_string(index=False))
