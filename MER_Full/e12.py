"""E12: Conditional Empirical-Bayes transfer utility (the user's proposal), same protocol as E11.

Per round every client trains locally from its personalised own-context model and uploads w_j. Client i then, for
each modality context s (the set of modalities available at test time: own set, and for full clients each
missing-modality state) and each modality block m in s, measures on its own fit data the transfer utility of donor j

    d_ij(x) = loss_i(x; own blocks)  -  loss_i(x; own blocks with block m replaced by donor j's block m)   (Brier)
    U^_ij^{m,s} = mean_x d_ij(x),   sigma2_ij = var_x d_ij(x) / n_i        (paired: improvement over own block)

Prior over all (i, j) pairs that share the context (m, s):  mu_{m,s} = mean U^,  tau2_{m,s} = max(var U^ - mean sigma2, 1e-8)
(method of moments). Shrinkage   U~ = tau2/(tau2+sigma2) U^ + sigma2/(tau2+sigma2) mu.
Weights alpha_ij^{m,s} = softmax_j(U~/T) over donors j != i holding m; aggregated block A_i^{m,s} = sum_j alpha w_j^m;
personalised model per context with the E08 EMA:  P_i^{s} <- beta P_i^{s} + (1 - beta) A_i^{s}, beta = .7.
Local training always starts from P_i^{own}; prediction in context s uses P_i^{s}.

Variants (ablations):
  ceb      the proposal.
  raw      no shrinkage (U~ = U^).
  raw_ns   no shrinkage, own-context weights in every state.
  ceb_ns   no conditioning on context: the own-context weights are used for every test state.
  donor    prior per donor j (its mean utility over receivers) instead of one global mu (E12b).
  T = 0 means the single best donor (argmax of U~).
Utilities use at most 500 of the client's fit samples; the pooled training-only MELD client
('_rest') uses its own context only. T in a small grid; T is chosen afterwards on the validation split (analyze_e12.py).
Output: results_e12/{dataset}_{scenario}.pkl in the E11 record format, method = '<variant>_T<T>'.
Usage: python e12.py --dataset crema --scenario S2 [--variants ceb,raw,ceb_ns] [--temps .003,.01,.03]
"""
import os
import argparse
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from e11 import get, probs, bri
import e06

BETA, U_MAX = .7, 500


def ctx_logits(w, x, mods):
    return sum(x[m] @ w[m].T for m in mods)


def utilities(clients, new, has, MODS):
    """U^, sigma2 for every client i, context name s, block m: arrays over donors j (nan where invalid)."""
    K = len(clients); U = {}
    for i, c in enumerate(clients):
        x, y = c['ux'], c['uy']; n = len(y)
        own = {m: x[m] @ new[i][m].T for m in c['mods']}
        Bm = {m: np.einsum('nd,kcd->knc', x[m], np.stack([w[m] for w in new])) for m in c['mods']}
        for s, ctx in c['states'].items():
            z0 = sum(own[m] for m in ctx)
            l0 = bri(probs(z0), y)
            for m in ctx:
                zj = z0[None] - own[m][None] + Bm[m]
                zj = zj - zj.max(2, keepdims=True); p = np.exp(zj); p /= p.sum(2, keepdims=True)
                lj = ((p - np.eye(p.shape[2])[y][None]) ** 2).sum(2)
                dd = l0[None] - lj
                u, v = dd.mean(1), dd.var(1, ddof=1) / n
                ok = has[m].copy(); ok[i] = False
                u[~ok] = np.nan; v[~ok] = np.nan
                U[(i, s, m)] = (u, v, frozenset(ctx))
    return U


def shrink(U, mode):
    """mode 'raw': U~ = U^; 'global': prior mu_{m,s}, tau2_{m,s} over all pairs (the proposal);
    'donor': prior per donor j and (m, s): mu_j = mean_i U^_ij, tau2_j = max(var_i U^_ij - mean_i sigma2_ij, 1e-8)
    (donor reputation; falls back to the global prior when fewer than 3 receivers see donor j)."""
    if mode == 'raw':
        return {k: u for k, (u, v, ctx) in U.items()}, None
    groups = {}
    for (i, s, m), (u, v, ctx) in U.items():
        groups.setdefault((m, ctx), []).append((u, v))
    prior = {}
    for key, l in groups.items():
        Us = np.stack([a for a, _ in l]); Vs = np.stack([b for _, b in l])
        uu, vv = Us[~np.isnan(Us)], Vs[~np.isnan(Vs)]
        mu_g, t2_g = uu.mean(), max(uu.var() - vv.mean(), 1e-8)
        if mode == 'global':
            prior[key] = (mu_g, t2_g)
        else:
            cnt = (~np.isnan(Us)).sum(0)
            with np.errstate(all='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore')
                mu = np.nanmean(Us, 0); t2 = np.maximum(np.nanvar(Us, 0) - np.nanmean(Vs, 0), 1e-8)
            few = cnt < 3
            mu[few] = mu_g; t2[few] = t2_g
            prior[key] = (mu, t2)
    out = {}
    for (i, s, m), (u, v, ctx) in U.items():
        mu, t2 = prior[(m, ctx)]
        out[(i, s, m)] = t2 / (t2 + v) * u + v / (t2 + v) * mu
    return out, prior


def variant_mode(variant):
    base = variant.removesuffix('_ns')
    modes = {'raw': 'raw', 'ceb': 'global', 'donor': 'donor'}
    if base not in modes:
        raise ValueError(f'Unknown E12 variant: {variant!r}')
    return modes[base]


def run(dataset, d, scenario, variant, T, seed, rounds, recs, curve):
    mode = variant_mode(variant)
    D, MODS, C, clients, dims = get(dataset, scenario, seed, d)
    sub = np.random.default_rng(3000 + seed)
    for c in clients:
        if not len(c['yv']):            # training-only pooled client (MELD '_rest'): own context only
            c['states'] = {'own': c['mods']}
        ix = sub.permutation(len(c['y']))[:U_MAX]   # utilities on at most U_MAX fit samples
        c['ux'] = {m: c['x'][m][ix] for m in MODS}; c['uy'] = c['y'][ix]
    rng = np.random.default_rng(seed)
    K = len(clients)
    zero = lambda: {m: np.zeros((C, dims[m])) for m in MODS}  # noqa: E731
    P = [{s: zero() for s in c['states']} for c in clients]
    has = {m: np.array([m in c['mods'] for c in clients]) for m in MODS}
    best = [dict(val=np.inf, round=0, snap=None) for _ in clients]
    name = f'{variant}_T{T:g}'
    for t in range(1, rounds + 1):
        new = []
        for k, c in enumerate(clients):
            w, _ = D.local_train(P[k]['own'], c['x'], c['y'], c['mods'], rng)
            full = zero(); full.update(w); new.append(full)
        Ut, _ = shrink(utilities(clients, new, has, MODS), mode)
        for i, c in enumerate(clients):
            for s, ctx in c['states'].items():
                src = 'own' if variant.endswith('_ns') else s
                agg = zero()
                for m in ctx:
                    u = Ut[(i, src, m)] if (i, src, m) in Ut else Ut[(i, 'own', m)]
                    ok = ~np.isnan(u)
                    if not ok.any():
                        agg[m] = new[i][m]; continue
                    a = np.zeros(K)
                    if T == 0:                       # T -> 0: the single best donor
                        a[np.flatnonzero(ok)[np.argmax(u[ok])]] = 1
                    else:
                        e = u[ok] / T; a[ok] = np.exp(e - e.max()); a /= a.sum()
                    agg[m] = np.tensordot(a, np.stack([w[m] for w in new]), 1)
                if s == 'own':
                    for m in c['mods']:
                        if m not in ctx:
                            agg[m] = new[i][m]
                P[i][s] = agg if t == 1 else {m: BETA * P[i][s][m] + (1 - BETA) * agg[m] for m in MODS}
        for k, c in enumerate(clients):
            if not len(c['yv']):
                continue
            pv = probs(ctx_logits(P[k]['own'], c['xv'], c['mods'])); vb = bri(pv, c['yv']).mean()
            tb = bri(probs(ctx_logits(P[k]['own'], c['xt'], c['mods'])), c['yt']).mean()
            curve.append((dataset, scenario, name, seed, t, c['id'], vb, tb))
            if vb < best[k]['val'] - 1e-12:
                best[k] = dict(val=vb, round=t, snap=snap(P[k], c))
    for k, c in enumerate(clients):
        if len(c['yv']):
            recs.append(dict(dataset=dataset, scenario=scenario, method=name, seed=seed, client=c['id'],
                             mods='+'.join(c['mods']), n_fit=len(c['y']), n_val=len(c['yv']),
                             best_round=best[k]['round'], yv=c['yv'], yt=c['yt'], es=best[k]['snap'],
                             final=snap(P[k], c)))


def snap(Pk, c):
    return {s: (probs(ctx_logits(Pk[s], c['xv'], ctx)), probs(ctx_logits(Pk[s], c['xt'], ctx)))
            for s, ctx in c['states'].items()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['crema', 'meld'])
    ap.add_argument('--scenario', required=True)
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--variants', default='ceb,raw,ceb_ns'); ap.add_argument('--temps', default='.003,.01,.03')
    ap.add_argument('--meld', default=os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz')); ap.add_argument('--out', default='results_e12'); ap.add_argument('--tag', default='')
    args = ap.parse_args()
    d = e06.load('emb') if args.dataset == 'crema' else dict(np.load(args.meld, allow_pickle=True))
    recs, curve = [], []
    for variant in args.variants.split(','):
        for T in map(float, args.temps.split(',')):
            for seed in range(args.seeds):
                run(args.dataset, d, args.scenario, variant, T, seed, args.rounds, recs, curve)
            print(args.dataset, args.scenario, variant, T, len(recs), flush=True)
    out = Path(args.out); out.mkdir(exist_ok=True)
    tag = f'{args.dataset}_{args.scenario}{args.tag}'
    pd.to_pickle(recs, out / f'{tag}.pkl')
    pd.DataFrame(curve, columns=['dataset', 'scenario', 'method', 'seed', 'round', 'client', 'val', 'test']).to_csv(
        out / f'curves_{tag}.csv', index=False)
