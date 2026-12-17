"""E06: re-implementation of FedMSplit (Chen & Zhang, KDD 2022) and Yin et al. (arXiv 2406.07915, 2024)
on CREMA-D with the E05 frozen embeddings, in the setting of those papers: every actor is a client that
trains, keeps a personalised model and is tested on its own held-out clips.

Model: one linear head ("block") per modality, logits summed (as in all E0x runs). No shared classifier block.
Clients: 91 actors. Local test = phrases MTI, TAI, TIE, TSI (XX level, 24 clips); local train = the rest.
Scenarios:
  S1 all clients have audio and video.
  S2 1/3 audio+video, 1/3 audio only, 1/3 video only (Yin et al.'s CREMA-D split).
  S3 S2 plus label skew: each client keeps 3 random classes in train and test (Yin et al.'s non-IID-1).
Methods (full participation, 50 rounds, 2 local epochs, SGD lr .035, batch 32, modality dropout for bimodal):
  local     : no communication.
  fedavg    : Multi-FedAvg, each block averaged over the clients holding it (sample-weighted).
  fedmsplit : per client and block, attentive aggregation w_agg = sum_l q_kl Om_j,kl w_lj / sum(...),
              Om_j,kl = max(cos(w_kj, w_lj), 0) (dot-product attention on normalised weights, kept >= 0),
              q_kl = ||Om_kl.||_1 / (1 + |B_k & B_l|); local SGD from own model with prox lambda ||w - w_agg||^2,
              lambda = 0.1. Random participation instead of the UCB bandit (paper's ablation: small effect).
  yin       : server keeps W_k^m = sum_k' xi^m_kk' w^m_k'; xi = masked softmax of xi_hat (init 1/K);
              grad of xi_hat_kk' = xi_kk' <w_k' - W_k, g_k>, g_k = -(w_k^new - W_k) / (lr * steps);
              eta_hat = 0.01 as in the paper. Clients start each round from W_k. No wireless scheduling (K_hat = K).
  ours      : client keeps P_k; after each round it ranks every compatible upload by its own training loss and
              sets P_k = beta P_k + (1 - beta) mean(top-5), beta = .7 (E08 rule); next round starts from P_k.
Usage: python e06.py [--seeds 5] [--rounds 50]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from run_full import load, metrics

TEST = ['MTI', 'TAI', 'TIE', 'TSI']
LR, EPOCHS, BATCH, K_TOP, BETA = .035, 2, 32, 5, .7
LAMBDA, ETA_HAT = .1, .01  # overridable by --lam / --eta_hat (sensitivity runs)
MODS = ('a', 'v')


def standardise(z, tr):
    return np.clip((z - z[tr].mean(0)) / np.maximum(z[tr].std(0), 1e-6), -4, 4)


def logits(w, x, mods, drop=None):
    out = 0
    for m in mods:
        part = x[m] @ w[m].T
        out = out + (part if drop is None else part * drop[m][:, None])
    return out


def local_train(w, x, y, mods, rng, prox=None):
    w = {m: w[m].copy() for m in mods}
    n = len(y); steps = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            ix = order[s:s + BATCH]; xb = {m: x[m][ix] for m in mods}
            drop = None
            if len(mods) == 2:
                u = rng.random(len(ix)); drop = {'a': (u >= .15).astype(float), 'v': (u < .85).astype(float)}
            z = logits(w, xb, mods, drop); z = z - z.max(1, keepdims=True)
            p = np.exp(z); p /= p.sum(1, keepdims=True); p[np.arange(len(ix)), y[ix]] -= 1
            for m in mods:
                g = (p * (drop[m][:, None] if drop else 1)).T @ xb[m] / len(ix)
                if prox is not None:
                    g = g + 2 * LAMBDA * (w[m] - prox[m])
                w[m] -= LR * g
            steps += 1
    return w, steps


def setup(d, scenario, seed):
    rng = np.random.default_rng(1000 + seed)
    sids = np.unique(d['sid']); test = np.isin(d['phrase'], TEST) & (d['level'] == 'XX')
    order = rng.permutation(len(sids))
    kinds = {}
    for r, k in enumerate(order):
        kinds[sids[k]] = ('a', 'v') if scenario == 'S1' or r % 3 == 0 else (('a',) if r % 3 == 1 else ('v',))
    classes = {s: (np.sort(rng.choice(6, 3, replace=False)) if scenario == 'S3' else np.arange(6)) for s in sids}
    # Standardise on all training clips of all clients (pooled statistics, as in the E0x runs).
    a = standardise(d['a'], ~test); v = standardise(d['b'], ~test)
    clients = []
    for s in sids:
        keep = (d['sid'] == s) & np.isin(d['y'], classes[s])
        tr, te = np.flatnonzero(keep & ~test), np.flatnonzero(keep & test)
        clients.append(dict(id=s, mods=kinds[s], x={'a': a[tr], 'v': v[tr]}, y=d['y'][tr],
                            xt={'a': a[te], 'v': v[te]}, yt=d['y'][te]))
    return clients, a.shape[1], v.shape[1]


def evaluate(w, c):
    out = {}
    for name, mods in [('own', c['mods'])] + ([('miss_v', ('a',))] if len(c['mods']) == 2 else []):
        loss, hit = metrics(logits(w, c['xt'], mods), c['yt'])
        out[name] = (loss.mean(), hit.mean())
    return out


def run(d, scenario, method, seed, rounds, rows):
    clients, da, dv = setup(d, scenario, seed)
    rng = np.random.default_rng(seed)
    K = len(clients); dims = {'a': da, 'v': dv}
    zero = lambda: {m: np.zeros((6, dims[m])) for m in MODS}  # noqa: E731
    model = [zero() for _ in clients]          # what each client starts the round from
    has = {m: np.array([m in c['mods'] for c in clients]) for m in MODS}
    n = np.array([len(c['y']) for c in clients], float)
    xi_hat = {m: np.full((K, K), 1 / K) for m in MODS}
    cur_xi = {m: np.zeros((K, K)) for m in MODS}; prev = None
    for t in range(1, rounds + 1):
        prox = None
        if method == 'fedmsplit':
            # attentive aggregation on current models (before local training), Eq. (8)/(10)
            unit = {m: np.stack([model[k][m].ravel() for k in range(K)]) for m in MODS}
            for m in MODS:
                unit[m] = unit[m] / np.maximum(np.linalg.norm(unit[m], axis=1, keepdims=True), 1e-12)
            om = {m: np.maximum(unit[m] @ unit[m].T, 0) * np.outer(has[m], has[m]) for m in MODS}
            common = sum(np.outer(has[m], has[m]).astype(float) for m in MODS)
            q = (om['a'] + om['v']) / (1 + common)
            prox = []
            for k in range(K):
                agg = {}
                for m in clients[k]['mods']:
                    wts = q[k] * om[m][k] + 1e-12 * has[m]
                    wts = wts / wts.sum()
                    agg[m] = np.tensordot(wts, np.stack([model[l][m] for l in range(K)]), 1)
                prox.append(agg)
        new, steps = [], []
        for k, c in enumerate(clients):
            w, s = local_train(model[k], c['x'], c['y'], c['mods'], rng, prox[k] if prox else None)
            full = zero(); full.update(w); new.append(full); steps.append(s)
        if method == 'local' or method == 'fedmsplit':
            model = new
        elif method == 'fedavg':
            g = {m: np.tensordot(n * has[m] / (n * has[m]).sum(), np.stack([w[m] for w in new]), 1) for m in MODS}
            model = [{m: g[m].copy() for m in MODS} for _ in clients]
        elif method == 'yin':
            W = []
            stacks = {m: np.stack([w[m] for w in new]) for m in MODS}
            for k in range(K):
                Wk = {}
                for m in MODS:
                    if not has[m][k]:
                        Wk[m] = np.zeros((6, dims[m])); continue
                    if prev is not None:
                        # Eq. (6)-(7): the local change from W_{k,t-1} estimates grad F_k(W_{k,t-1}); chain rule
                        # through the previous aggregation W_{k,t-1} = sum xi_{t-1} w_{t-1}.
                        g = -(new[k][m] - model[k][m]) / (LR * steps[k])
                        pxi, pstack = prev[m][k], prev['stack'][m]
                        grad = pxi * np.einsum('kij,ij->k', pstack - model[k][m][None], g)
                        xi_hat[m][k] -= ETA_HAT * grad * has[m]
                    e = np.exp(xi_hat[m][k] - xi_hat[m][k][has[m]].max()) * has[m]
                    Wk[m] = np.tensordot(e / e.sum(), stacks[m], 1)
                    cur_xi[m][k] = e / e.sum()
                W.append(Wk)
            prev = {m: cur_xi[m].copy() for m in MODS}; prev['stack'] = stacks
            model = W
        elif method == 'ours':
            P = []
            for k, c in enumerate(clients):
                cand = [w for w in new if all(np.any(w[m]) for m in c['mods'])]
                loss = np.array([metrics(logits(w, c['x'], c['mods']), c['y'])[0].mean() for w in cand])
                top = np.argsort(loss)[:K_TOP]
                mean = {m: np.mean([cand[i][m] for i in top], 0) for m in MODS}
                prev = model[k] if t > 1 else mean
                P.append({m: BETA * prev[m] + (1 - BETA) * mean[m] for m in MODS})
            model = P
        if t in (1, 5, 10, 20, 30, 50, rounds):
            for k, c in enumerate(clients):
                for state, (l, acc) in evaluate(model[k], c).items():
                    rows.append(dict(scenario=scenario, method=method, seed=seed, round=t, client=c['id'],
                                     mods='+'.join(c['mods']), state=state, brier=l, acc=acc))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--scenario', default='S1,S2,S3'); ap.add_argument('--methods', default='local,fedavg,fedmsplit,yin,ours')
    ap.add_argument('--eta_hat', type=float, default=.01); ap.add_argument('--lam', type=float, default=.1)
    ap.add_argument('--tag', default=''); ap.add_argument('--out', default='results_e06')
    args = ap.parse_args()
    LAMBDA, ETA_HAT = args.lam, args.eta_hat
    d = load('emb'); rows = []
    for scenario in args.scenario.split(','):
        for method in args.methods.split(','):
            for seed in range(args.seeds):
                run(d, scenario, method, seed, args.rounds, rows)
            print(scenario, method, len(rows), flush=True)
    out = Path(args.out); out.mkdir(exist_ok=True)
    pd.DataFrame(rows).assign(eta_hat=args.eta_hat, lam=args.lam).to_csv(
        out / f'curves_{args.scenario.replace(",", "")}{args.tag}.csv', index=False)
