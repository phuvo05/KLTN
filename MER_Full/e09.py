"""E09: reconstruction vs selective fusion for a missing or noisy video channel.

Same federated training, folds, support/query and noise model as run_full.py (E04/E05).
Video reconstruction from audio: ridge regression b ~ a W fitted on source actors only. Ridge is exactly
federatable: every source sends A'A and A'B once and the server sums them, so it is computed here as a sum.
lambda and the per-dimension residual variance come from 5-fold grouped CV over source actors.
With linear heads, mean imputation of the standardised video (b = 0) equals dropping the channel, so the
"drop" strategy also covers mean imputation.

Strategies (video logits use the base checkpoint's video head; audio head = base, or the pooled donor):
  missing: drop | recon (b_hat) | recon_soft (weight on recon logits in {0,.25,.5,.75,1} chosen on support;
           weight 0 = drop, so this is selective fusion over the reconstruction)
  noise  : noisy (use as is) | drop | soft (selective fusion on the noisy video) | recon (ignore noisy, use
           b_hat) | recon_soft | denoise (Gaussian posterior mean of b given noisy b and b_hat, noise model
           known) | denoise_soft | select (pick any of the 15 weighted options above on support)
Usage: python e09.py {hand|emb} [--seeds 5] [--rounds 20] [--folds 5]
"""
import argparse
from pathlib import Path
import numpy as np
from run_full import train, partition, standard, pred, metrics, load, save, WEIGHTS, TEMPS

LAMBDAS = 10. ** np.arange(-1, 5.5, .5)
CACHE = {}


def ridge(A, B, lam):
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B)


def fit_recon(a, b, groups):
    """Grouped 5-fold CV over source actors for lambda; residual variance from out-of-fold predictions."""
    users = np.random.default_rng(7).permutation(np.unique(groups))
    parts = np.array_split(users, 5)
    err = np.zeros(len(LAMBDAS)); oof = {lam: np.zeros_like(b) for lam in LAMBDAS}
    for part in parts:
        te = np.isin(groups, part); tr = ~te
        AtA, AtB = a[tr].T @ a[tr], a[tr].T @ b[tr]
        for i, lam in enumerate(LAMBDAS):
            W = np.linalg.solve(AtA + lam * np.eye(a.shape[1]), AtB)
            oof[lam][te] = a[te] @ W
            err[i] += ((a[te] @ W - b[te]) ** 2).sum()
    lam = LAMBDAS[err.argmin()]
    s2 = np.maximum(((oof[lam] - b) ** 2).mean(0), 1e-3)
    return ridge(a, b, lam), s2, lam


def r2(pred_b, b):
    return 1 - ((pred_b - b) ** 2).sum() / ((b - b.mean(0)) ** 2).sum()


def run(kind, mode, d, seed, fold, folds, rounds, logs, scores, recon_log):
    sp = partition(d, fold, folds); tr = sp == 0; c = d['sid']; y = d['y']
    a = standard(d['a'], tr); b = standard(d['b'], tr)
    x = np.c_[a, b]; da = a.shape[1]
    base, donors, _ = train(x, y, c, tr, da, seed, fold, mode, rounds, logs)
    if (kind, fold) not in CACHE:  # depends only on the fold's source data
        CACHE[(kind, fold)] = fit_recon(a[tr], b[tr], c[tr])
    W, s2, lam = CACHE[(kind, fold)]
    if seed == 0 and mode == 'partial':
        rec = sp > 0
        recon_log.append(dict(kind=kind, fold=fold, lam=lam, r2_receivers=r2(a[rec] @ W, b[rec]),
                              r2_sources_cv=1 - s2.sum() / b[tr].var(0).sum()))
    prec = 1 / s2 + .25 / .75  # posterior precision per dimension, noise b~ = .5 b + sqrt(.75) eps
    for person in np.unique(c[sp > 0]):
        h = np.flatnonzero((sp == 1) & (c == person)); q = np.flatnonzero((sp == 2) & (c == person))
        if np.bincount(y[h], minlength=6).min() < 1:
            continue
        ix = np.r_[h, q]; u = x[ix]; labels = y[ix]; n = len(h)
        rng = np.random.default_rng(10000 + int(person) + seed * 100000)
        noisy = u.copy()
        noisy[:, da:] = .5 * u[:, da:] + np.sqrt(.75) * rng.normal(size=u[:, da:].shape)
        heads = np.stack([pred(m, u, da)[0] for m in [base, *donors.values()]])
        # Pooled donor exactly as in run_full.py (state-agnostic).
        sec = {'both': pred(base, u, da)[1], 'noise': pred(base, noisy, da)[1], 'missing': 0}
        pooled = np.mean([metrics(heads + s, labels)[0][:, :n].mean(1) for s in sec.values()], axis=0).argmin()
        b_hat = u[:, :da] @ W
        b_post = (b_hat / s2 + (.5 / .75) * noisy[:, da:]) / prec
        video = dict(noisy=sec['noise'], recon=b_hat @ base.second.weight.detach().numpy().T,
                     denoise=b_post @ base.second.weight.detach().numpy().T)
        for who, head in [('', heads[0]), ('p_', heads[pooled])]:
            def score(logits):
                loss, hit = metrics(logits, labels)
                return loss[..., n:].mean(-1), hit[..., n:].mean(-1), loss[..., :n].mean(-1)
            def weighted(v):
                return score(head[None] + WEIGHTS[:, None, None] * v[None])
            for state in ('missing', 'noise'):
                row = dict(kind=kind, mode=mode, seed=seed, fold=fold, person=person, state=state, who=who or 'base')
                out = {}
                drop = score(head)
                out['drop'] = (drop[0], drop[1])
                opts = [('recon', video['recon'])] if state == 'missing' else \
                       [('soft', video['noisy']), ('recon', video['recon']), ('denoise', video['denoise'])]
                pool_q, pool_a, pool_s = [], [], []
                for name, v in opts:
                    qloss, acc, sup = weighted(v)
                    if name == 'soft':
                        out['noisy'] = (qloss[-1], acc[-1])
                    else:
                        out[name] = (qloss[-1], acc[-1])
                    j = sup.argmin()
                    out[name + '_soft' if name != 'soft' else 'soft'] = (qloss[j], acc[j])
                    pool_q += list(qloss); pool_a += list(acc); pool_s += list(sup)
                if state == 'noise':
                    j = int(np.argmin(pool_s)); out['select'] = (pool_q[j], pool_a[j])
                # Calibration controls: temperature (and weight) chosen jointly on support.
                def tempered(v):
                    logits = head[None, None] + WEIGHTS[None, :, None, None] * v[None, None]
                    qloss, acc, sup = score(logits / TEMPS[:, None, None, None])
                    j = np.unravel_index(sup.argmin(), sup.shape)
                    return qloss[j], acc[j]
                out['drop_temp'] = tempered(np.zeros_like(head))
                out['recon_soft_temp'] = tempered(video['recon'])
                if state == 'noise':
                    out['soft_temp'] = tempered(video['noisy'])
                for k, (l, acc) in out.items():
                    row[k] = l; row[k + '_acc'] = acc
                scores.append(row)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('kind', choices=['hand', 'emb'])
    p.add_argument('--seeds', type=int, default=5); p.add_argument('--rounds', type=int, default=20)
    p.add_argument('--folds', type=int, default=5)
    args = p.parse_args()
    d = load(args.kind)
    out = Path('results_e09') / args.kind; out.mkdir(parents=True, exist_ok=True)
    logs, scores, recon_log = [], [], []
    for mode in ('partial', 'full'):
        for seed in range(args.seeds):
            for fold in range(args.folds):
                run(args.kind, mode, d, seed, fold, args.folds, args.rounds, logs, scores, recon_log)
            print(mode, seed, len(scores), flush=True)
    import pandas as pd  # rows for 'missing' and 'noise' have different strategy columns
    pd.DataFrame(scores).to_csv(out / 'scores.csv', index=False); save(out / 'recon.csv', recon_log)
