"""E04/E05: the pilot protocol on the full CREMA-D (91 actors, 6 classes).

Same federated training as archive/MER_PFLlib_Pilot/Pilot/run.py (PFLlib clientAVG + Server, linear head per
channel, modality dropout 15/15/70, SGD lr 0.035, batch 32, 2 local epochs, 20 rounds). Changes:
  * 91 actors split into 5 folds by a fixed permutation (seed 2026); each fold holds out ~18 receivers,
    the other ~73 actors are sources.
  * Support = phrases DFA, IOM, ITH, IWW (XX level) = 24 labels per receiver (4 per class);
    support12 = DFA, IOM only (12 labels). Query = all other clips of the receiver.
  * Controls added after review: per-person temperature scaling chosen on support (calibration
    baseline for the channel gate) and a same-size split-half null for rank flips.
Usage: python run_full.py {hand|emb} [--seeds 5] [--rounds 20] [--folds 5]
"""
import sys, copy, csv, random, argparse
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'vendor'))
import torch
import numpy as np
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import kendalltau
from flcore.servers.serverbase import Server
from flcore.clients.clientavg import clientAVG
torch.set_num_threads(1)

SUPPORT = ['DFA', 'IOM', 'ITH', 'IWW']
SUPPORT12 = ['DFA', 'IOM']
TEMPS = np.exp(np.linspace(np.log(.5), np.log(4), 15))
WEIGHTS = np.linspace(0, 1, 5)


def save(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


class Head(nn.Module):
    def __init__(self, da, db, k):
        super().__init__()
        self.da = da
        self.first = nn.Linear(da, k, bias=False)
        self.second = nn.Linear(db, k, bias=False)
        nn.init.zeros_(self.first.weight); nn.init.zeros_(self.second.weight)

    def forward(self, x):
        a = self.first(x[:, :self.da]); b = self.second(x[:, self.da:])
        if self.training:
            u = torch.rand(len(x), 1)
            return a * (u >= .15) + b * (u < .85)
        return a + b


class User(clientAVG):
    def load_train_data(self, batch_size=None):
        return DataLoader(self.samples, batch_size=self.batch_size, shuffle=True, drop_last=False)


def train(x, y, c, train_idx, da, seed, fold, mode, rounds, logs):
    ids = np.unique(c[train_idx]); online = mode == 'partial'; k = int(y.max() + 1)
    args = SimpleNamespace(device='cpu', dataset='full', num_classes=k, global_rounds=rounds,
        local_epochs=2, batch_size=32, local_learning_rate=.035, model=Head(da, x.shape[1] - da, k),
        num_clients=len(ids), join_ratio=.75 if online else 1., random_join_ratio=False, few_shot=0,
        algorithm='FedAvg', time_select=False, goal='full', time_threthold=float('inf'), save_folder_name='',
        top_cnt=5, auto_break=False, eval_gap=1, client_drop_rate=.15 if online else 0.,
        train_slow_rate=0, send_slow_rate=0, dlg_eval=False, dlg_gap=1, batch_num_per_client=1,
        num_new_clients=0, fine_tuning_epoch_new=0, learning_rate_decay=False, learning_rate_decay_gamma=1.)
    server = Server(args, seed)
    for i in ids:
        ix = np.flatnonzero(train_idx & (c == i))
        client = User(args, int(i), len(ix), 0, train_slow=False, send_slow=False)
        client.samples = TensorDataset(torch.tensor(x[ix], dtype=torch.float32), torch.tensor(y[ix], dtype=torch.long))
        server.clients.append(client)
    random.seed(seed + 100 * fold); np.random.seed(seed + 100 * fold); torch.manual_seed(seed + 100 * fold)
    size = sum(p.numel() * p.element_size() for p in args.model.parameters())
    for t in range(rounds):
        server.selected_clients = server.select_clients()
        server.send_models()
        for client in server.selected_clients: client.train()
        server.receive_models()
        assert abs(sum(server.uploaded_weights) - 1) < 1e-7
        logs.append(dict(seed=seed, fold=fold, mode=mode, round=t + 1, selected=len(server.selected_clients),
                         uploaded=' '.join(map(str, server.uploaded_ids)), down_bytes=size * len(ids),
                         up_bytes=size * len(server.uploaded_ids)))
        if t == rounds - 1:
            before = copy.deepcopy(server.global_model)
            donors = {i: copy.deepcopy(m) for i, m in zip(server.uploaded_ids, server.uploaded_models)}
        server.aggregate_parameters()
    return before, donors, server.global_model


def partition(d, fold, folds):
    """0 = source, 1 = receiver support, 2 = receiver query."""
    c = d['sid']; users = np.random.default_rng(2026).permutation(np.unique(c))
    test = np.isin(c, np.array_split(users, folds)[fold])
    support = np.isin(d['phrase'], SUPPORT) & (d['level'] == 'XX')
    return np.where(test, np.where(support, 1, 2), 0)


def standard(z, tr):
    return np.clip((z - z[tr].mean(0)) / np.maximum(z[tr].std(0), 1e-6), -4, 4)


def pred(net, x, da):
    return x[:, :da] @ net.first.weight.detach().numpy().T, x[:, da:] @ net.second.weight.detach().numpy().T


def metrics(logits, y):
    z = logits - logits.max(-1, keepdims=True)
    p = np.exp(z); p /= p.sum(-1, keepdims=True)
    return ((p - np.eye(p.shape[-1])[y]) ** 2).sum(-1), p.argmax(-1) == y


def winner(loss):
    return 1 + loss[1:].argmin()


def load(kind):
    with np.load(f'crema_full_{kind}.npz') as z:
        d = dict(z)
    if kind == 'emb':
        # Fixed a priori: average of the 12 transformer layers of wav2vec2-base (layer 0 = CNN output excluded).
        d['a'] = d.pop('a_layers').astype(np.float32)[:, 1:].mean(1)
    return d


def run(kind, mode, d, seed, fold, folds, rounds, logs, scores, details):
    sp = partition(d, fold, folds); tr = sp == 0; c = d['sid']; y = d['y']
    a = standard(d['a'], tr); b = standard(d['b'], tr)
    x = np.c_[a, b]; da = a.shape[1]
    base, donors, avg = train(x, y, c, tr, da, seed, fold, mode, rounds, logs)
    ids = list(donors)
    assert not set(ids) & set(c[sp > 0])
    for person in np.unique(c[sp > 0]):
        h = np.flatnonzero((sp == 1) & (c == person)); q = np.flatnonzero((sp == 2) & (c == person))
        assert len(q) > 0 and not np.intersect1d(h, q).size
        if np.bincount(y[h], minlength=6).min() < 1:
            continue  # need every class at least once in support
        ix = np.r_[h, q]; u = x[ix]; labels = y[ix]; n = len(h)
        s12 = np.isin(d['phrase'][h], SUPPORT12)
        rng = np.random.default_rng(10000 + int(person) + seed * 100000)
        noisy = u.copy()
        noisy[:, da:] = .5 * u[:, da:] + np.sqrt(.75) * rng.normal(size=u[:, da:].shape)
        candidates = np.stack([pred(m, u, da)[0] for m in [base, *donors.values()]])
        results = {}
        for state, v in [('both', u), ('noise', noisy), ('missing', u)]:
            second = pred(base, v, da)[1] if state != 'missing' else 0
            results[state] = metrics(candidates + second, labels)
        pooled = np.mean([v[0][:, :n].mean(1) for v in results.values()], axis=0).argmin()
        static = results['both'][0][:, :n].mean(1).argmin()
        clean = results['both'][0][:, n:].mean(1)
        single_loss, single_hit = results['missing'][0][0], results['missing'][1][0]
        order = rng.permutation(len(q)); half = order[:len(q) // 2] + n; other = order[len(q) // 2:] + n
        for state, (loss, hit) in results.items():
            cal = loss[:, :n].mean(1); risk = loss[:, n:].mean(1)
            r = winner(risk); r0 = winner(clean)
            v = noisy if state == 'noise' else u
            ag, bg = pred(avg, v, da)
            la, ha = metrics(ag + (bg if state != 'missing' else 0), labels)
            row = dict(kind=kind, mode=mode, seed=seed, fold=fold, person=person, state=state, support=n,
                       query=len(q), count=len(ids), changed=int(r != r0), tau=kendalltau(clean[1:], risk[1:]).statistic,
                       donor_regret=risk[r0] - risk[r], best_clean=ids[r0 - 1], best_state=ids[r - 1])
            oracle = risk.argmin()  # true oracle, may keep the checkpoint
            for name, j in dict(base=0, static=static, pooled=pooled, context=cal.argmin(), oracle=oracle).items():
                row[name] = risk[j]; row[name + '_acc'] = hit[j, n:].mean(); row[name + '_id'] = ([0] + ids)[j]
            pick12 = loss[:, :n][:, s12].mean(1).argmin()
            pool12 = np.mean([v0[0][:, :n][:, s12].mean(1) for v0 in results.values()], axis=0).argmin()
            row['context12'] = risk[pick12]; row['pooled12'] = risk[pool12]
            # Channel gate: keep both channels or audio only, chosen on support.
            use_single = single_loss[:n].mean() < loss[0, :n].mean()
            row['single'] = single_loss[n:].mean(); row['single_acc'] = single_hit[n:].mean()
            row['gate'] = row['single'] if use_single else row['base']
            row['gate_acc'] = row['single_acc'] if use_single else row['base_acc']
            row['choose_single'] = int(use_single)
            # Soft video weight and calibration control on the base checkpoint.
            b2 = pred(base, v, da)[1] if state != 'missing' else np.zeros_like(candidates[0])
            sl, sh = metrics(candidates[0] + WEIGHTS[:, None, None] * b2, labels)
            j = sl[:, :n].mean(1).argmin()
            row['soft'] = sl[j, n:].mean(); row['soft_acc'] = sh[j, n:].mean(); row['soft_weight'] = WEIGHTS[j] if state != 'missing' else np.nan
            row['fixed_half'] = sl[2, n:].mean()
            tl, th = metrics((candidates[0] + b2)[None] / TEMPS[:, None, None], labels)
            j = tl[:, :n].mean(1).argmin()
            row['temp'] = tl[j, n:].mean(); row['temp_acc'] = th[j, n:].mean(); row['temp_T'] = TEMPS[j]
            row['fedavg'] = la[n:].mean(); row['fedavg_acc'] = ha[n:].mean()
            row['harm'] = int(row['context'] > row['pooled'] + 1e-9)
            # Split-query diagnostics; never used by a selector.
            both = results['both'][0]
            w_both_half = winner(both[:, half].mean(1))
            row['flip_null'] = int(w_both_half != winner(both[:, other].mean(1)))
            row['flip_cross'] = int(w_both_half != winner(loss[:, other].mean(1)))
            row['same_state_flip'] = int(winner(loss[:, half].mean(1)) != winner(loss[:, other].mean(1)))
            row['half_gain'] = loss[w_both_half, other].mean() - loss[winner(loss[:, half].mean(1)), other].mean()
            scores.append(row)
            for j, id_ in enumerate([0] + ids):
                details.append(dict(mode=mode, seed=seed, fold=fold, person=person, state=state,
                                    donor=id_, cal=cal[j], risk=risk[j], utility=risk[0] - risk[j]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('kind', choices=['hand', 'emb'])
    p.add_argument('--seeds', type=int, default=5); p.add_argument('--rounds', type=int, default=20)
    p.add_argument('--folds', type=int, default=5)
    args = p.parse_args()
    d = load(args.kind)
    out = Path('results') / args.kind; out.mkdir(parents=True, exist_ok=True)
    logs, scores, details = [], [], []
    for mode in ('partial', 'full'):
        for seed in range(args.seeds):
            for fold in range(args.folds):
                run(args.kind, mode, d, seed, fold, args.folds, args.rounds, logs, scores, details)
            print(mode, seed, len(scores), flush=True)
    for name, rows in [('rounds', logs), ('scores', scores), ('donors', details)]:
        save(out / (name + '.csv'), rows)
