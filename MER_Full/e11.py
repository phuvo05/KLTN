"""E11: does adaptive shrinkage towards the local model make the donor rule ('ours') good on both datasets?

E06 (CREMA-D, ~60 clips per client): local >= ours. E10 (MELD, sparse clients): ours >> local.
Here every client holds out 20% of its own training data as a validation set (same split for every method), and
  1. every method is early-stopped per client on that validation set (best round by own-state val Brier);
  2. post hoc (analyze_e11.py) the early-stopped probabilities of a federated method A and of 'local' are mixed,
     p = alpha p_local + (1 - alpha) p_A, with alpha chosen on the validation set (per client, global, or shrunk).
Datasets / scenarios: CREMA-D S1, S2, S3 (e06.setup) and MELD F, I (e10.setup). Models, local training and the
five methods are exactly those of e06/e10 (linear head per modality, logits summed).
Output: results_e11/{dataset}_{scenario}.pkl (per method/seed/client: best round, labels, val and test
probabilities per test state at the best round and at the last round) and curves_*.csv (own-state val/test Brier
per round).
Usage: python e11.py --dataset crema --scenario S2 [--seeds 5] [--rounds 50]
"""
import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import e06
import e10

LR, K_TOP, BETA, ETA_HAT, VAL_FRAC = .035, 5, .7, .01, .2


def probs(z):
    z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)


def bri(p, y):
    return ((p - np.eye(p.shape[1])[y]) ** 2).sum(1)


def get(dataset, scenario, seed, d):
    if dataset == 'crema':
        D, mods_all, C = e06, ('a', 'v'), 6
        clients, da, dv = e06.setup(d, scenario, seed); dims = {'a': da, 'v': dv}
        states = lambda c: {'own': c['mods'], **({'miss_v': ('a',)} if len(c['mods']) == 2 else {})}  # noqa: E731
    else:
        D, mods_all, C = e10, e10.MODS, 7
        clients, dims = e10.setup(d, scenario, seed)
        states = lambda c: ({k: (c['mods'] if v is None else v) for k, v in e10.STATES.items()}  # noqa: E731
                            if len(c['mods']) == 3 else {'own': c['mods']})
    rng = np.random.default_rng(2000 + seed)
    for c in clients:
        n = len(c['y']); idx = rng.permutation(n)
        nv = int(round(VAL_FRAC * n)) if len(c['yt']) else 0
        v, f = idx[:nv], idx[nv:]
        c['xv'] = {m: c['x'][m][v] for m in mods_all}; c['yv'] = c['y'][v]
        c['x'] = {m: c['x'][m][f] for m in mods_all}; c['y'] = c['y'][f]
        c['states'] = states(c)
    return D, mods_all, C, clients, dims


def snapshot(D, w, c):
    out = {}
    for s, mods in c['states'].items():
        out[s] = (probs(D.logits(w, c['xv'], mods)), probs(D.logits(w, c['xt'], mods)))
    return out


def run(dataset, d, scenario, method, seed, rounds, recs, curve):
    D, MODS, C, clients, dims = get(dataset, scenario, seed, d)
    rng = np.random.default_rng(seed)
    K = len(clients)
    zero = lambda: {m: np.zeros((C, dims[m])) for m in MODS}  # noqa: E731
    model = [zero() for _ in clients]
    has = {m: np.array([m in c['mods'] for c in clients]) for m in MODS}
    n = np.array([len(c['y']) for c in clients], float)
    xi_hat = {m: np.full((K, K), 1 / K) for m in MODS}
    cur_xi = {m: np.zeros((K, K)) for m in MODS}; prev = None
    best = [dict(val=np.inf, round=0, snap=None) for _ in clients]
    for t in range(1, rounds + 1):
        prox = None
        if method == 'fedmsplit':
            om = {}
            for m in MODS:
                u = np.stack([model[k][m].ravel() for k in range(K)])
                u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
                om[m] = np.maximum(u @ u.T, 0) * np.outer(has[m], has[m])
            common = sum(np.outer(has[m], has[m]).astype(float) for m in MODS)
            q = sum(om.values()) / (1 + common)
            prox = []
            for k in range(K):
                agg = {}
                for m in clients[k]['mods']:
                    wts = q[k] * om[m][k] + 1e-12 * has[m]; wts = wts / wts.sum()
                    agg[m] = np.tensordot(wts, np.stack([model[l][m] for l in range(K)]), 1)
                prox.append(agg)
        new, steps = [], []
        for k, c in enumerate(clients):
            w, s = D.local_train(model[k], c['x'], c['y'], c['mods'], rng, prox[k] if prox else None)
            full = zero(); full.update(w); new.append(full); steps.append(s)
        if method in ('local', 'fedmsplit'):
            model = new
        elif method == 'fedavg':
            g = {m: np.tensordot(n * has[m] / (n * has[m]).sum(), np.stack([w[m] for w in new]), 1) for m in MODS}
            model = [{m: g[m].copy() for m in MODS} for _ in clients]
        elif method == 'yin':
            W = []; stacks = {m: np.stack([w[m] for w in new]) for m in MODS}
            for k in range(K):
                Wk = {}
                for m in MODS:
                    if not has[m][k]:
                        Wk[m] = np.zeros((C, dims[m])); continue
                    if prev is not None:
                        g = -(new[k][m] - model[k][m]) / (LR * steps[k])
                        grad = prev[m][k] * np.einsum('kij,ij->k', prev['stack'][m] - model[k][m][None], g)
                        xi_hat[m][k] -= ETA_HAT * grad * has[m]
                    e = np.exp(xi_hat[m][k] - xi_hat[m][k][has[m]].max()) * has[m]
                    cur_xi[m][k] = e / e.sum(); Wk[m] = np.tensordot(cur_xi[m][k], stacks[m], 1)
                W.append(Wk)
            prev = {m: cur_xi[m].copy() for m in MODS}; prev['stack'] = stacks
            model = W
        elif method == 'ours':
            P = []
            for k, c in enumerate(clients):
                cand = [w for w in new if all(np.any(w[m]) for m in c['mods'])]
                loss = np.array([bri(probs(D.logits(w, c['x'], c['mods'])), c['y']).mean() for w in cand])
                top = np.argsort(loss)[:K_TOP]
                mean = {m: np.mean([cand[i][m] for i in top], 0) for m in MODS}
                pk = model[k] if t > 1 else mean
                P.append({m: BETA * pk[m] + (1 - BETA) * mean[m] for m in MODS})
            model = P
        for k, c in enumerate(clients):
            if not len(c['yv']):
                continue
            pv = probs(D.logits(model[k], c['xv'], c['mods'])); vb = bri(pv, c['yv']).mean()
            tb = bri(probs(D.logits(model[k], c['xt'], c['mods'])), c['yt']).mean()
            curve.append((dataset, scenario, method, seed, t, c['id'], vb, tb))
            if vb < best[k]['val'] - 1e-12:
                best[k] = dict(val=vb, round=t, snap=snapshot(D, model[k], c))
    for k, c in enumerate(clients):
        if not len(c['yv']):
            continue
        recs.append(dict(dataset=dataset, scenario=scenario, method=method, seed=seed, client=c['id'],
                         mods='+'.join(c['mods']), n_fit=len(c['y']), n_val=len(c['yv']), best_round=best[k]['round'],
                         yv=c['yv'], yt=c['yt'], es=best[k]['snap'], final=snapshot(D, model[k], c)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['crema', 'meld'])
    ap.add_argument('--scenario', required=True)
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--methods', default='local,fedavg,fedmsplit,yin,ours')
    ap.add_argument('--meld', default=os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz'))
    args = ap.parse_args()
    d = e06.load('emb') if args.dataset == 'crema' else dict(np.load(args.meld, allow_pickle=True))
    recs, curve = [], []
    for method in args.methods.split(','):
        for seed in range(args.seeds):
            run(args.dataset, d, args.scenario, method, seed, args.rounds, recs, curve)
        print(args.dataset, args.scenario, method, len(recs), flush=True)
    out = Path('results_e11'); out.mkdir(exist_ok=True)
    tag = f'{args.dataset}_{args.scenario}'
    pd.to_pickle(recs, out / f'{tag}.pkl')
    pd.DataFrame(curve, columns=['dataset', 'scenario', 'method', 'seed', 'round', 'client', 'val', 'test']).to_csv(
        out / f'curves_{tag}.csv', index=False)
