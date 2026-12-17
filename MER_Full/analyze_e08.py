"""E08 curves and paired contrasts (person-level, as in analyze_full.py)."""
from pathlib import Path
import numpy as np
import pandas as pd


def stats(diff, rng):
    boot = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(1)
    perm = np.abs((rng.choice([-1, 1], size=(10000, len(diff))) * diff).mean(1))
    return (*np.quantile(boot, [.025, .975]), (1 + (perm >= abs(diff.mean()) - 1e-12).sum()) / 10001)


d = pd.concat([pd.read_csv(f) for f in sorted(Path('results_e08').glob('emb_curves_s*.csv'))])
assert d.seed.nunique() == 5, d.seed.unique()
methods = ['global', 'one_pooled', 'topk_pooled', 'ema_pooled', 'ema_context']
curve = d.groupby(['round', 'state', 'person'])[methods + [m + '_acc' for m in methods]].mean() \
         .groupby(['round', 'state']).mean()
curve.to_csv('results_e08/curves.csv')
rows = []
for (r, state), g in d[d['round'].isin([20, 50, 100])].groupby(['round', 'state']):
    rng = np.random.default_rng(44)
    for a, b in [('ema_pooled', 'global'), ('ema_pooled', 'one_pooled'), ('topk_pooled', 'one_pooled'),
                 ('ema_pooled', 'topk_pooled'), ('ema_context', 'ema_pooled'), ('one_pooled', 'global')]:
        diff = (g[a] - g[b]).groupby(g.person).mean().to_numpy()
        lo, hi, p = stats(diff, rng)
        rows.append(dict(round=r, state=state, A=a, B=b, delta=diff.mean(), lo=lo, hi=hi, p_perm=p,
                         lower=int((diff < -1e-9).sum()), higher=int((diff > 1e-9).sum())))
c = pd.DataFrame(rows); c.to_csv('results_e08/contrasts.csv', index=False)
pd.set_option('display.width', 250)
print(curve[methods].round(4).to_string())
print(curve[[m + '_acc' for m in methods]].round(4).to_string())
print(c.round(5).to_string(index=False))
