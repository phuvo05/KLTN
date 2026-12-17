"""E09 summaries and paired contrasts (same statistics as analyze_full.py)."""
from pathlib import Path
import numpy as np
import pandas as pd


def stats(diff, rng):
    """Percentile bootstrap CI over receivers and two-sided sign-flip permutation p (as in analyze_full.py)."""
    boot = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(1)
    perm = np.abs((rng.choice([-1, 1], size=(10000, len(diff))) * diff).mean(1))
    return (*np.quantile(boot, [.025, .975]), (1 + (perm >= abs(diff.mean()) - 1e-12).sum()) / 10001)


PAIRS = {'missing': [('recon', 'drop'), ('recon_soft', 'drop'), ('recon_soft', 'recon'),
                     ('drop_temp', 'drop'), ('recon_soft_temp', 'drop_temp'), ('recon_soft', 'drop_temp')],
         'noise': [('drop', 'noisy'), ('soft', 'noisy'), ('recon', 'noisy'), ('denoise', 'noisy'),
                   ('recon_soft', 'soft'), ('denoise_soft', 'soft'), ('denoise', 'soft'), ('select', 'soft'),
                   ('denoise_soft', 'recon_soft'), ('soft_temp', 'soft'), ('recon_soft_temp', 'soft_temp')]}
rows, con = [], []
for kind in ('hand', 'emb'):
    path = Path('results_e09') / kind / 'scores.csv'
    if not path.exists():
        continue
    d = pd.read_csv(path)
    for (mode, state, who), g in d.groupby(['mode', 'state', 'who']):
        per = g.groupby('person').mean(numeric_only=True)
        cols = [c for c in per.columns if c not in ('seed', 'fold') and not c.endswith('_acc')]
        rows.append(dict(kind=kind, mode=mode, state=state, who=who, people=len(per),
                         **{c: per[c].mean() for c in cols}, **{c + '_acc': per[c + '_acc'].mean() for c in cols}))
        rng = np.random.default_rng(44)
        for a, b in PAIRS[state]:
            for suffix in ('', '_acc'):
                diff = (g[a + suffix] - g[b + suffix]).groupby(g.person).mean().to_numpy()
                lo, hi, p = stats(diff, rng)
                con.append(dict(kind=kind, mode=mode, state=state, who=who, A=a + suffix, B=b + suffix,
                                delta=diff.mean(), lo=lo, hi=hi, p_perm=p, lower=int((diff < -1e-9).sum()),
                                tie=int((abs(diff) <= 1e-9).sum()), higher=int((diff > 1e-9).sum())))
s, c = pd.DataFrame(rows), pd.DataFrame(con)
s.to_csv('results_e09/summary.csv', index=False); c.to_csv('results_e09/contrasts.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(s[s['mode'] == 'partial'].round(4).to_string(index=False))
print(c[(c['mode'] == 'partial') & ~c.A.str.endswith('_acc')].round(5).to_string(index=False))
for kind in ('hand', 'emb'):
    f = Path('results_e09') / kind / 'recon.csv'
    if f.exists():
        print(pd.read_csv(f).round(4).to_string(index=False))
