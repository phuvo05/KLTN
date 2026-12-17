"""E08: continuous personalised aggregation over 100 rounds (E05 embeddings, partial participation).

Same sources, receivers, support/query split, noise model and PFLlib FedAvg as run_full.py, run for 100 rounds.
Receivers never train and never upload. Each round they see the uploaded models (as in run_full.py) and:
  global      : the FedAvg model after the round
  one_pooled  : best single candidate (global or an upload, whole model) by support Brier pooled over states
  topk_pooled : parameter mean of the K best candidates by pooled support Brier
  ema_pooled  : P_t = beta P_{t-1} + (1 - beta) topk_pooled_t   (continuous aggregation, state-agnostic)
  ema_context : the same but one personal model per channel state, ranked by that state's support Brier
K = 5 and beta = 0.7 are fixed a priori, not tuned. Query labels are never used by any rule.
Usage: python e08.py [--seeds 5] [--rounds 100] [--folds 5] [--kind emb]
"""
import argparse, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from run_full import train as _unused, partition, standard, metrics, load, Head, User, Server  # noqa: F401
from types import SimpleNamespace
from torch.utils.data import TensorDataset

K, BETA = 5, .7
CHECK = {1, 2, 5, 10, 20, 30, 50, 75, 100}
STATES = ('both', 'noise', 'missing')


def weights(m):
    return m.first.weight.detach().numpy().copy(), m.second.weight.detach().numpy().copy()


def make_server(x, y, c, tr, da, seed, fold, rounds):
    ids = np.unique(c[tr]); k = int(y.max() + 1)
    args = SimpleNamespace(device='cpu', dataset='full', num_classes=k, global_rounds=rounds, local_epochs=2,
        batch_size=32, local_learning_rate=.035, model=Head(da, x.shape[1] - da, k), num_clients=len(ids),
        join_ratio=.75, random_join_ratio=False, few_shot=0, algorithm='FedAvg', time_select=False, goal='e08',
        time_threthold=float('inf'), save_folder_name='', top_cnt=5, auto_break=False, eval_gap=1,
        client_drop_rate=.15, train_slow_rate=0, send_slow_rate=0, dlg_eval=False, dlg_gap=1,
        batch_num_per_client=1, num_new_clients=0, fine_tuning_epoch_new=0, learning_rate_decay=False,
        learning_rate_decay_gamma=1.)
    server = Server(args, seed)
    for i in ids:
        ix = np.flatnonzero(tr & (c == i))
        cl = User(args, int(i), len(ix), 0, train_slow=False, send_slow=False)
        cl.samples = TensorDataset(torch.tensor(x[ix], dtype=torch.float32), torch.tensor(y[ix], dtype=torch.long))
        server.clients.append(cl)
    random.seed(seed + 100 * fold); np.random.seed(seed + 100 * fold); torch.manual_seed(seed + 100 * fold)
    return server


def run(d, seed, fold, folds, rounds, rows):
    sp = partition(d, fold, folds); tr = sp == 0; c = d['sid']; y = d['y']
    a = standard(d['a'], tr); b = standard(d['b'], tr); da = a.shape[1]
    x = np.c_[a, b]
    server = make_server(x, y, c, tr, da, seed, fold, rounds)
    people = []
    for person in np.unique(c[sp > 0]):
        h = np.flatnonzero((sp == 1) & (c == person)); q = np.flatnonzero((sp == 2) & (c == person))
        if np.bincount(y[h], minlength=6).min() < 1:
            continue
        ix = np.r_[h, q]; u = x[ix]
        rng = np.random.default_rng(10000 + int(person) + seed * 100000)
        noisy = u[:, da:].copy() * .5 + np.sqrt(.75) * rng.normal(size=u[:, da:].shape)
        views = {'both': u[:, da:], 'noise': noisy, 'missing': None}
        people.append(dict(person=person, A=u[:, :da], V=views, y=y[ix], n=len(h),
                           ema={'pooled': None, **{s: None for s in STATES}}))

    def loss(W1, W2, p, state, part):
        logit = p['A'] @ W1.T if W1.ndim == 2 else np.einsum('nd,mkd->mnk', p['A'], W1)
        if state != 'missing':
            v = p['V'][state]
            logit = logit + (v @ W2.T if W2.ndim == 2 else np.einsum('nd,mkd->mnk', v, W2))
        l, hit = metrics(logit, p['y'])
        sl = slice(0, p['n']) if part == 'support' else slice(p['n'], None)
        return l[..., sl].mean(-1), hit[..., sl].mean(-1)

    for t in range(1, rounds + 1):
        server.selected_clients = server.select_clients(); server.send_models()
        for cl in server.selected_clients: cl.train()
        server.receive_models(); server.aggregate_parameters()
        G = weights(server.global_model)
        ups = [weights(m) for m in server.uploaded_models]
        W1 = np.stack([G[0]] + [w[0] for w in ups]); W2 = np.stack([G[1]] + [w[1] for w in ups])
        for p in people:
            sup = {s: loss(W1, W2, p, s, 'support')[0] for s in STATES}
            pooled = np.mean([sup[s] for s in STATES], axis=0)
            top = np.argsort(pooled)[:K]
            tk = (W1[top].mean(0), W2[top].mean(0))
            p['ema']['pooled'] = tk if p['ema']['pooled'] is None else \
                tuple(BETA * e + (1 - BETA) * n for e, n in zip(p['ema']['pooled'], tk))
            for s in STATES:
                ts = np.argsort(sup[s])[:K]; tks = (W1[ts].mean(0), W2[ts].mean(0))
                p['ema'][s] = tks if p['ema'][s] is None else \
                    tuple(BETA * e + (1 - BETA) * n for e, n in zip(p['ema'][s], tks))
            if t not in CHECK:
                continue
            j = pooled.argmin()
            for s in STATES:
                models = dict(global_=G, one_pooled=(W1[j], W2[j]), topk_pooled=tk,
                              ema_pooled=p['ema']['pooled'], ema_context=p['ema'][s])
                row = dict(seed=seed, fold=fold, person=p['person'], round=t, state=s)
                for name, (w1, w2) in models.items():
                    l, acc = loss(w1, w2, p, s, 'query')
                    row[name.rstrip('_')] = l; row[name.rstrip('_') + '_acc'] = acc
                rows.append(row)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--rounds', type=int, default=100)
    ap.add_argument('--folds', type=int, default=5); ap.add_argument('--kind', default='emb')
    ap.add_argument('--seed0', type=int, default=0, help='first seed; run seeds seed0..seed0+seeds-1')
    args = ap.parse_args()
    d = load(args.kind); rows = []
    seeds = range(args.seed0, args.seed0 + args.seeds)
    for seed in seeds:
        for fold in range(args.folds):
            run(d, seed, fold, args.folds, args.rounds, rows)
            print(seed, fold, len(rows), flush=True)
    out = Path('results_e08'); out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f'{args.kind}_curves_s{args.seed0}-{seeds[-1]}.csv', index=False)
