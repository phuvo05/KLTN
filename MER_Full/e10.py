"""E10: MELD with three modalities (text, audio, video), clients = speakers, frozen encoders (prepare_meld.py).

Same model and protocol as E06 (linear head per modality, logits summed, every client trains and keeps a
personalised model), extended to M = 3 and 7 classes.
Clients: (main speaker, season) pairs with >= 30 training and >= 10 dev+test utterances. Local train = their MELD train
utterances, local test = their dev+test utterances. Other speakers' train utterances are pooled into one extra
client that trains but is not evaluated (so their data is not lost).
Scenarios:
  F  all clients hold t, a, v.
  I  modality incongruity as FedMSplit: each client holds each modality with prob .5 (resampled if empty).
Methods: local, fedavg, fedmsplit, yin, ours (see e06.py). Modality dropout during training: each present
modality is dropped with prob .15 independently (never all).
Test states for clients holding all three: own, miss_t, miss_a, miss_v, only_t.
Extra per-client rule evaluated post hoc ('gate'): on the client's own training data choose which subset of its
modalities to use at test time (for the state at hand), as in the pilot's experiment 1.
Usage: python e10.py [--seeds 5] [--rounds 50] [--scenario F,I]
"""
import os
import argparse, itertools
from pathlib import Path
import numpy as np
import pandas as pd

LR, EPOCHS, BATCH, LAMBDA, ETA_HAT, K_TOP, BETA, C = .035, 2, 32, .1, .01, 5, .7, 7
MODS = ('t', 'a', 'v')
MAIN = {'Joey', 'Ross', 'Rachel', 'Phoebe', 'Monica', 'Chandler'}


def brier(z, y):
    z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    oh = np.eye(C)[y]
    return ((p - oh) ** 2).sum(1), (p.argmax(1) == y).astype(float), p.argmax(1)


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
            if len(mods) > 1:
                keep = rng.random((len(ix), len(mods))) >= .15
                empty = ~keep.any(1); keep[empty, rng.integers(len(mods), size=empty.sum())] = True
                drop = {m: keep[:, i].astype(float) for i, m in enumerate(mods)}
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
    train = d['split'] == 'train'
    x = {}
    for m in MODS:
        z = d[m]; mu, sd = z[train].mean(0), np.maximum(z[train].std(0), 1e-6)
        x[m] = np.clip((z - mu) / sd, -4, 4)
    # Client = (main character, season): six main speakers hold 82% of utterances, so splitting by season gives
    # enough clients for personalisation while keeping each client one speaker. 'All' is not a person.
    spk = np.array([f'{s}|{e}' if s in MAIN else '_' for s, e in zip(d['speaker'], d['season'])])
    ntr = pd.Series(spk[train]).value_counts(); nte = pd.Series(spk[~train]).value_counts()
    chosen = [s for s in ntr.index if s != '_' and ntr[s] >= 30 and nte.get(s, 0) >= 10]
    groups = [(s, np.flatnonzero(train & (spk == s)), np.flatnonzero(~train & (spk == s))) for s in chosen]
    groups.append(('_rest', np.flatnonzero(train & ~np.isin(spk, chosen)), np.array([], int)))
    clients = []
    for s, tr, te in groups:
        if scenario == 'F' or s == '_rest':
            mods = MODS
        else:
            while True:
                keep = rng.random(3) < .5
                if keep.any():
                    break
            mods = tuple(m for m, k in zip(MODS, keep) if k)
        clients.append(dict(id=s, mods=mods, x={m: x[m][tr] for m in MODS}, y=d['y'][tr],
                            xt={m: x[m][te] for m in MODS}, yt=d['y'][te]))
    return clients, {m: x[m].shape[1] for m in MODS}


def subsets(mods):
    return [s for r in range(1, len(mods) + 1) for s in itertools.combinations(mods, r)]


STATES = {'own': None, 'miss_t': ('a', 'v'), 'miss_a': ('t', 'v'), 'miss_v': ('t', 'a'), 'only_t': ('t',)}


def evaluate(w, c):
    out = {}
    if not len(c['yt']):
        return out
    states = STATES if len(c['mods']) == 3 else {'own': None}
    for name, avail in states.items():
        avail = c['mods'] if avail is None else avail
        l, h, pr = brier(logits(w, c['xt'], avail), c['yt'])
        # gate: choose the subset of available modalities with the lowest training loss
        tr_loss = {s: brier(logits(w, c['x'], s), c['y'])[0].mean() for s in subsets(avail)}
        best = min(tr_loss, key=tr_loss.get)
        lg, hg, pg = brier(logits(w, c['xt'], best), c['yt'])
        out[name] = dict(brier=l.mean(), acc=h.mean(), gate=lg.mean(), gate_acc=hg.mean(), gate_set='+'.join(best),
                         pred=pr, pred_gate=pg)
    return out


def run(d, scenario, method, seed, rounds, rows, preds):
    clients, dims = setup(d, scenario, seed)
    rng = np.random.default_rng(seed)
    K = len(clients)
    zero = lambda: {m: np.zeros((C, dims[m])) for m in MODS}  # noqa: E731
    model = [zero() for _ in clients]
    has = {m: np.array([m in c['mods'] for c in clients]) for m in MODS}
    n = np.array([len(c['y']) for c in clients], float)
    xi_hat = {m: np.full((K, K), 1 / K) for m in MODS}
    cur_xi = {m: np.zeros((K, K)) for m in MODS}; prev = None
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
            w, s = local_train(model[k], c['x'], c['y'], c['mods'], rng, prox[k] if prox else None)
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
                loss = np.array([brier(logits(w, c['x'], c['mods']), c['y'])[0].mean() for w in cand])
                top = np.argsort(loss)[:K_TOP]
                mean = {m: np.mean([cand[i][m] for i in top], 0) for m in MODS}
                prev_k = model[k] if t > 1 else mean
                P.append({m: BETA * prev_k[m] + (1 - BETA) * mean[m] for m in MODS})
            model = P
        if t in (1, 5, 10, 20, 30, 50, rounds):
            for k, c in enumerate(clients):
                for state, r in evaluate(model[k], c).items():
                    rows.append(dict(scenario=scenario, method=method, seed=seed, round=t, client=c['id'],
                                     mods='+'.join(c['mods']), state=state, n_test=len(c['yt']),
                                     **{k2: v for k2, v in r.items() if not k2.startswith('pred')}))
                    if t == rounds:
                        preds.append(dict(scenario=scenario, method=method, seed=seed, state=state, client=c['id'],
                                          y=c['yt'], pred=r['pred'], pred_gate=r['pred_gate']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--scenario', default='F,I'); ap.add_argument('--methods', default='local,fedavg,fedmsplit,yin,ours')
    ap.add_argument('--data', default=os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz'))
    args = ap.parse_args()
    d = dict(np.load(args.data, allow_pickle=True)); rows, preds = [], []
    for scenario in args.scenario.split(','):
        for method in args.methods.split(','):
            for seed in range(args.seeds):
                run(d, scenario, method, seed, args.rounds, rows, preds)
            print(scenario, method, len(rows), flush=True)
    out = Path('results_e10'); out.mkdir(exist_ok=True)
    tag = args.scenario.replace(',', '')
    pd.DataFrame(rows).to_csv(out / f'curves_{tag}.csv', index=False)
    pd.to_pickle(preds, out / f'preds_{tag}.pkl')
