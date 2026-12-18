"""E14: when should a client accept donor knowledge? (protocol v2, raw weights, T locked from E12d validation)

One loop for every stage. Per round: official local uploads (training RNG = seed, as E12/E13); U_train utilities;
Raw candidate A (softmax(U_train/T) weights over the block-compatible pool, self excluded, context on, then the E12
EMA); reject action R = this round's upload; new P_i^s[m] = R + g (A - R) (core.gating). g = 1 is Raw bit for bit.
Methods (one trajectory each; gates change the next round's training, so nothing is post-processed):
 stage a  always     Raw + audits at rounds 1, 5, 10, 25, 50 (U_train, U_cf2, U_cf5, U_previous, aggregate
                     signals) on the same federation state; audits draw from rng 70000+100*seed+t only
          audit80    Raw where 20% of every evaluable client's fitting set is never trained on (fresh audit set,
                     rng 80000+seed); same audits plus utilities of donors and of the actual action on fresh data
 stage b  never, hard_train, hard_cf2, hard_cf5, hard_previous  (g = 1[max_j U_gate,j > 0], weights from U_train),
          self (E12e: self in the pool with utility 0, g = 1)
 stage c  agg_block  outer 2-fold inside the fitting set: per fold an auxiliary local fit on the other fold (from the
                     round-start checkpoint), donor weights from utilities on that other fold (<= 500 samples),
                     candidate A_f after the EMA, R_f = auxiliary fit; U_agg = pooled mean of Brier(R_f) - Brier(A_f)
                     on the scored fold with block m replaced (other blocks of R_f kept); g = 1[U_agg > 0]
          agg_joint  same, all blocks of the state replaced at once, one g per state
          best_oof   j* = argmax utility on the fitting fold, scored on the other fold (donor block, no EMA)
 stage d  corr_k1/3/5  anchors J (rng 60000+seed, independent of U): b_hat = mean_J(U_cf2 - U_train) with crossfit2
                     computed for the anchors only; g = 1[max_j U_train,j + b_hat > 0]
          agg_lcb_k<kappa>  g = 1[U_agg - kappa SE > 0], SE from the paired aggregate deltas
Fallbacks (pre-registered): empty pool -> keep R (logged); aggregate score with n < 2 / missing SE -> reject;
corr with b_hat undefined -> reject. Estimators for gates use rng 50000+seed (never the training stream).
Cost per job: official / auxiliary local fits, model-sample forwards, donor blocks downloaded (0 for never),
float32 bytes, CPU and wall time without audits, peak RSS (one process per job).

Usage (from MER_Full/):
  python -m experiments.e14 --stage a --dataset crema --scenario S1 --protocol v2 --seeds 1 --rounds 3 --smoke --T .001 --out results_e14a/smoke
  python -m experiments.e14 --stage a --dataset all --scenario all --protocol v2 --seeds 5 --rounds 50 --resume --jobs 8 --out results_e14a/full
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from core import protocol
from core.gating import (ANCHOR_BUDGETS, AUDIT_ROUNDS, KAPPAS, anchor_offset, apply_gate, brier_rows,
                         choose_anchors, hard_gate, score_gate)
from core.weights import donor_weights
from e11 import bri, probs
from e12 import BETA, U_MAX, ctx_logits, snap
from experiments.e12d_temperature import PAIRS, load, sha256
from experiments.e12e_factorial import read_tsel
from experiments.e12f_crossfit import deltas, estimate, folds, to_uv

HERE = Path(__file__).resolve().parent.parent
FRESH = .2


def _specs():
    sp = {'always': dict(stage='a', gate='always', audit=True),
          'audit80': dict(stage='a', gate='always', audit=True, fresh=FRESH),
          'never': dict(stage='b', gate='never'),
          'self': dict(stage='b', gate='always', self_pool=True)}
    for e, nm in (('train', 'hard_train'), ('crossfit2', 'hard_cf2'), ('crossfit5', 'hard_cf5'),
                  ('previous', 'hard_previous')):
        sp[nm] = dict(stage='b', gate='hard', est=e)
    for g in ('agg_block', 'agg_joint', 'best_oof'):
        sp[g] = dict(stage='c', gate=g)
    for k in ANCHOR_BUDGETS:
        sp[f'corr_k{k}'] = dict(stage='d', gate='corr', k=k)
    for k in KAPPAS[1:]:
        sp[f'agg_lcb_k{k:g}'] = dict(stage='d', gate='agg_lcb', kappa=k)
    return sp


SPECS = _specs()
CODE_FILES = ['e06.py', 'e10.py', 'e11.py', 'e12.py', 'core/weights.py', 'core/protocol.py', 'core/gating.py',
              'experiments/e12f_crossfit.py', 'experiments/e14.py']


# ---------------------------------------------------------------------------------------------- estimators
def cf_anchor(i, c, P_own, new, D, MODS, zero, rng, cnt, anchors, k=2):
    """crossfit<k> utilities (same fold scheme and fits as e12f.estimate) for the anchor donors only.
    anchors: {(s, m): donor ids}; returns {(s, m): u over all donors, nan outside the anchors}."""
    pool_ix = c['uix']; n = len(c['y']); K = len(new)
    parts = [pool_ix[f] for f in folds(len(pool_ix), k, rng)]
    acc = defaultdict(list)
    for part in parts:
        keep = np.setdiff1d(np.arange(n), part)
        w, _ = D.local_train(P_own, {m: c['x'][m][keep] for m in MODS}, c['y'][keep], c['mods'], rng)
        cnt['fits_aux'] += 1
        own = zero(); own.update(w)
        xf = {m: c['x'][m][part] for m in MODS}; yf = c['y'][part]
        for (s, m), J in anchors.items():
            if len(J):
                acc[(s, m)].append(deltas(own, [new[j] for j in J], xf, yf, c['states'][s], m))
                cnt['fwd'] += (len(J) + 1) * len(part)
    out = {}
    for (s, m), J in anchors.items():
        u = np.full(K, np.nan)
        if len(J):
            u[J] = np.concatenate(acc[(s, m)], 1).mean(1)
        out[(s, m)] = u
    return out


def agg_signals(i, c, P_i, new, D, MODS, zero, rng, T, has, t, cnt, proxy=False):
    """Outer 2-fold aggregate-action utilities. Returns {'block': {(s,m): (U, se, n)}, 'joint': {s: (U, se, n)},
    'best': {(s,m): (U, n)}, 'proxy': {(s,m): (proxy, insample_max)}}; None when a fold has < 2 samples."""
    n = len(c['y'])
    if n < 4:
        return None
    perm = rng.permutation(n); halves = [np.sort(perm[:n // 2]), np.sort(perm[n // 2:])]
    blk, jnt, bst, prx = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for f in (0, 1):
        ev, fit = halves[f], halves[1 - f]
        w, _ = D.local_train(P_i['own'], {m: c['x'][m][fit] for m in MODS}, c['y'][fit], c['mods'], rng)
        cnt['fits_aux'] += 1
        R = zero(); R.update(w)
        wix = rng.permutation(fit)[:U_MAX]
        xw = {m: c['x'][m][wix] for m in MODS}; yw = c['y'][wix]
        xe = {m: c['x'][m][ev] for m in MODS}; ye = c['y'][ev]
        for s, ctx in c['states'].items():
            A, star = {}, {}
            for m in ctx:
                u, _ = to_uv(deltas(R, new, xw, yw, ctx, m), i, has[m]); cnt['fwd'] += (len(new) + 1) * len(yw)
                a = donor_weights(u, T)
                agg = R[m] if a is None else np.tensordot(a, np.stack([x[m] for x in new]), 1)
                A[m] = agg if t == 1 else BETA * P_i[s][m] + (1 - BETA) * agg
                ok = np.flatnonzero(~np.isnan(u))
                star[m] = ok[np.argmax(u[ok])] if len(ok) else None
                if proxy and a is not None:
                    ue, _ = to_uv(deltas(R, new, xe, ye, ctx, m), i, has[m])
                    prx[(s, m)].append((len(ye), float(np.nansum(a * np.nan_to_num(ue))), float(np.nanmax(ue))))
            zR = sum(xe[q] @ R[q].T for q in ctx); lR = brier_rows(zR, ye); cnt['fwd'] += 2 * len(ye)
            for m in ctx:
                zA = zR - xe[m] @ R[m].T + xe[m] @ A[m].T
                blk[(s, m)].append(lR - brier_rows(zA, ye)); cnt['fwd'] += len(ye)
                if star[m] is not None:
                    zB = zR - xe[m] @ R[m].T + xe[m] @ new[star[m]][m].T
                    bst[(s, m)].append(lR - brier_rows(zB, ye)); cnt['fwd'] += len(ye)
            zJ = sum(xe[q] @ A[q].T for q in ctx)
            jnt[s].append(lR - brier_rows(zJ, ye))

    def stat(lst):
        d = np.concatenate(lst); k = len(d)
        return float(d.mean()), (float(d.std(ddof=1) / np.sqrt(k)) if k >= 2 else np.nan), k
    out = dict(block={k: stat(v) for k, v in blk.items()}, joint={k: stat(v) for k, v in jnt.items()},
               best={k: stat(v)[::2] for k, v in bst.items()}, proxy={})
    for k, v in prx.items():
        ns = np.array([a for a, _, _ in v], float)
        out['proxy'][k] = (float(np.dot(ns, [b for _, b, _ in v]) / ns.sum()), float(max(c_ for _, _, c_ in v)))
    return out


def action_delta(x, y, R, A, ctx, m=None):
    """Per-sample Brier(R) - Brier(A) using only the blocks of ctx; m = None replaces every block of ctx (joint),
    otherwise only block m is taken from A and the other blocks of R are kept."""
    zR = sum(x[q] @ R[q].T for q in ctx)
    zA = (sum(x[q] @ A[q].T for q in ctx) if m is None else zR - x[m] @ R[m].T + x[m] @ A[m].T)
    return brier_rows(zR, y) - brier_rows(zA, y)


def action_fresh(c, R, A, ctx, m=None):
    """Mean action utility on the fresh audit set."""
    d = action_delta(c['fx'], c['fy'], R, A, ctx, m)
    return float(d.mean()), len(d)


# ---------------------------------------------------------------------------------------------- main loop
def run(dataset, d, scenario, method, T, seed, rounds, recs, curve, diag, ghist, audit, cost):
    spec = SPECS[method]
    D, MODS, C, clients, dims = protocol.get_v2(dataset, scenario, seed, d)
    if spec.get('fresh'):
        rf = np.random.default_rng(80000 + seed)
        for c in clients:
            if not len(c['yv']):
                continue
            n = len(c['y']); p = rf.permutation(n); h = int(round(spec['fresh'] * n))
            fr, keep = np.sort(p[:h]), np.sort(p[h:])
            c['fx'] = {m: c['x'][m][fr] for m in MODS}; c['fy'] = c['y'][fr]
            c['x'] = {m: c['x'][m][keep] for m in MODS}; c['y'] = c['y'][keep]
            c['idx'] = dict(c['idx'], fit=c['idx']['fit'][keep], fresh=c['idx']['fit'][fr])
    sub = np.random.default_rng(3000 + seed)
    for c in clients:
        if not len(c['yv']):
            c['states'] = {'own': c['mods']}
        ix = sub.permutation(len(c['y']))[:U_MAX]
        c['uix'] = ix; c['ux'] = {m: c['x'][m][ix] for m in MODS}; c['uy'] = c['y'][ix]
    rng = np.random.default_rng(seed)
    rng_g = np.random.default_rng(50000 + seed)
    rng_a = np.random.default_rng(60000 + seed)
    zero = lambda: {m: np.zeros((C, dims[m])) for m in MODS}  # noqa: E731
    P = [{s: zero() for s in c['states']} for c in clients]
    has = {m: np.array([m in c['mods'] for c in clients]) for m in MODS}
    best = [dict(val=np.inf, round=0, snap=None) for _ in clients]
    cnt = cost
    for t in range(1, rounds + 1):
        new = []
        for k, c in enumerate(clients):
            w, _ = D.local_train(P[k]['own'], c['x'], c['y'], c['mods'], rng); cnt['fits_official'] += 1
            full = zero(); full.update(w); new.append(full)
        Ut = {}
        for i, c in enumerate(clients):
            dd, _ = estimate('train', i, c, P[i], new, D, MODS, zero, None, dict(fits=0))
            for (s, m), x in dd.items():
                Ut[(i, s, m)] = to_uv(x, i, has[m]); cnt['fwd'] += (len(new) + 1) * len(c['uy'])
        # Raw candidates A (exactly the E12 update) for every client and state
        cand, wts = [], []
        for i, c in enumerate(clients):
            Ai, Wi = {}, {}
            for s, ctx in c['states'].items():
                agg = zero()
                for m in ctx:
                    u = Ut[(i, s, m)][0] if (i, s, m) in Ut else Ut[(i, 'own', m)][0]
                    if spec.get('self_pool'):
                        u = u.copy(); u[i] = 0.0
                    a = donor_weights(u, T); Wi[(s, m)] = a
                    if spec['gate'] != 'never':      # every pool donor is downloaded to score its utility
                        nd = int((~np.isnan(u)).sum()) - (1 if spec.get('self_pool') else 0)
                        cnt['donor_blocks'] += nd; cnt['bytes'] += nd * C * dims[m] * 4
                    if a is None:
                        agg[m] = new[i][m]; continue
                    agg[m] = np.tensordot(a, np.stack([w[m] for w in new]), 1)
                if s == 'own':
                    for m in c['mods']:
                        if m not in ctx:
                            agg[m] = new[i][m]
                Ai[s] = agg if t == 1 else {m: BETA * P[i][s][m] + (1 - BETA) * agg[m] for m in MODS}
            cand.append(Ai); wts.append(Wi)
        # audits on this federation state (separate RNG, excluded from cost)
        if spec.get('audit') and t in AUDIT_ROUNDS:
            ta = time.time(); tp = time.process_time()
            rs = np.random.default_rng(70000 + 100 * seed + t); junk = defaultdict(float)
            for i, c in enumerate(clients):
                if not len(c['yv']):
                    continue
                ests = {'train': {k[1:]: v for k, v in Ut.items() if k[0] == i}}
                for e in ('crossfit2', 'crossfit5', 'previous'):
                    dd, _ = estimate(e, i, c, P[i], new, D, MODS, zero, rs, dict(fits=0))
                    ests[e] = {k: to_uv(x, i, has[k[1]]) for k, x in dd.items()}
                ag = agg_signals(i, c, P[i], new, D, MODS, zero, rs, T, has, t, junk, proxy=True)
                for s, ctx in c['states'].items():
                    jf = action_fresh(c, new[i], cand[i][s], ctx) if 'fx' in c else (np.nan, 0)
                    for m in ctx:
                        row = dict(round=t, client=c['id'], state=s, mod=m,
                                   pool=np.flatnonzero(~np.isnan(ests['train'][(s, m)][0])).astype(np.int16))
                        for e, key in (('train', 'tr'), ('crossfit2', 'cf2'), ('crossfit5', 'cf5'),
                                       ('previous', 'prev')):
                            row['U_' + key], row['V_' + key] = (x.astype(np.float32) for x in ests[e][(s, m)])
                        if ag is not None:
                            row['agg_U'], row['agg_se'], row['agg_n'] = ag['block'][(s, m)]
                            row['joint_U'], row['joint_se'], row['joint_n'] = ag['joint'][s]
                            row['best_U'], row['best_n'] = ag['best'].get((s, m), (np.nan, 0))
                            row['proxy'], row['insample_max'] = ag['proxy'].get((s, m), (np.nan, np.nan))
                        if 'fx' in c:
                            uf, vf = to_uv(deltas(new[i], new, c['fx'], c['fy'], ctx, m), i, has[m])
                            row['U_fresh'], row['V_fresh'] = uf.astype(np.float32), vf.astype(np.float32)
                            row['aggfresh_U'], row['fresh_n'] = action_fresh(c, new[i], cand[i][s], ctx, m)
                            row['jointfresh_U'] = jf[0]
                        audit.append(row)
            cnt['audit_wall'] += time.time() - ta; cnt['audit_cpu'] += time.process_time() - tp
        # gates
        for i, c in enumerate(clients):
            G = {}
            gt = spec['gate']
            if gt in ('agg_block', 'agg_joint', 'best_oof', 'agg_lcb'):
                ag = agg_signals(i, c, P[i], new, D, MODS, zero, rng_g, T, has, t, cnt)
            if gt == 'hard' and spec['est'] != 'train':
                dd, inf = estimate(spec['est'], i, c, P[i], new, D, MODS, zero, rng_g, dict(fits=0))
                cnt['fits_aux'] += inf['extra_fits']
                Ug = {k: to_uv(x, i, has[k[1]]) for k, x in dd.items()}
                cnt['fwd'] += sum(x.size + x.shape[1] for x in dd.values())
            if gt == 'corr':
                anchors = {}
                for s, ctx in c['states'].items():
                    for m in ctx:
                        valid = np.flatnonzero(~np.isnan(Ut[(i, s, m)][0]))
                        anchors[(s, m)] = choose_anchors(valid, spec['k'], rng_a)
                ucf = cf_anchor(i, c, P[i]['own'], new, D, MODS, zero, rng_g, cnt, anchors)
            for s, ctx in c['states'].items():
                for m in ctx:
                    utr = Ut[(i, s, m)][0]
                    if wts[i][(s, m)] is None:
                        g, fb = 0.0, True
                    elif gt == 'always':
                        g, fb = 1.0, False
                    elif gt == 'never':
                        g, fb = 0.0, False
                    elif gt == 'hard':
                        g = hard_gate(utr if spec['est'] == 'train' else Ug[(s, m)][0]); fb = g is None
                        g = 0.0 if g is None else g
                    elif gt == 'corr':
                        b = anchor_offset(ucf[(s, m)], utr, anchors[(s, m)]); fb = not np.isfinite(b)
                        g = 0.0 if fb else hard_gate(utr + b)
                    elif ag is None:
                        g, fb = 0.0, True
                    elif gt == 'agg_block':
                        U, se, n = ag['block'][(s, m)]; g, fb = score_gate(U, n), n < 1
                    elif gt == 'agg_lcb':
                        U, se, n = ag['block'][(s, m)]; g, fb = score_gate(U, n, se, spec['kappa']), n < 2
                    elif gt == 'agg_joint':
                        U, se, n = ag['joint'][s]; g, fb = score_gate(U, n), n < 1
                    elif gt == 'best_oof':
                        U, n = ag['best'].get((s, m), (np.nan, 0)); g, fb = score_gate(U, n), n < 1
                    else:
                        raise ValueError(gt)
                    G[(s, m)] = g
                    if len(c['yv']):
                        ghist.setdefault((c['id'], s, m), []).append(g)
                        diag.append((t, s != 'own', m, g, fb))
            for s, ctx in c['states'].items():
                A = cand[i][s]
                P[i][s] = {m: (apply_gate(new[i][m], A[m], G[(s, m)]) if m in ctx else A[m]) for m in MODS}
        for k, c in enumerate(clients):
            if not len(c['yv']):
                continue
            pv = probs(ctx_logits(P[k]['own'], c['xv'], c['mods'])); vb = bri(pv, c['yv']).mean()
            tb = bri(probs(ctx_logits(P[k]['own'], c['xt'], c['mods'])), c['yt']).mean()
            curve.append((dataset, scenario, method, seed, t, c['id'], vb, tb))
            if vb < best[k]['val'] - 1e-12:
                best[k] = dict(val=vb, round=t, snap=snap(P[k], c))
    for k, c in enumerate(clients):
        if len(c['yv']):
            recs.append(dict(dataset=dataset, scenario=scenario, method=method, seed=seed, client=c['id'],
                             mods='+'.join(c['mods']), n_fit=len(c['y']), n_val=len(c['yv']),
                             best_round=best[k]['round'], yv=c['yv'], yt=c['yt'], es=best[k]['snap'],
                             final=snap(P[k], c)))
    return {c['id']: c['idx'] for c in clients}


def new_cost():
    return defaultdict(float, fits_official=0., fits_aux=0., fwd=0., donor_blocks=0., bytes=0., audit_wall=0.,
                       audit_cpu=0.)


def job_key(ds, sc, m, seed):
    return f'{ds}_{sc}_{m}_s{seed}'


def do_job(arg):
    (ds, sc, m, seed), T, rounds, meld, out, cfg_hash = arg
    key = job_key(ds, sc, m, seed)
    d = load(ds, meld)
    t0, c0 = time.time(), time.process_time()
    recs, curve, diag, gh, aud, cost = [], [], [], {}, [], new_cost()
    split = run(ds, d, sc, m, T, seed, rounds, recs, curve, diag, gh, aud, cost)
    cost = dict(cost)
    cost.update(wall=time.time() - t0 - cost['audit_wall'], cpu=time.process_time() - c0 - cost['audit_cpu'],
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    obj = dict(key=key, cfg_hash=cfg_hash, job=dict(dataset=ds, scenario=sc, method=m, T=T, seed=seed), recs=recs,
               curve=curve, diag=pd.DataFrame(diag, columns=['round', 'missing', 'mod', 'g', 'fallback']),
               ghist={k: np.asarray(v, dtype=np.float32) for k, v in gh.items()}, audit=aud, split=split,
               cost=cost, seconds=time.time() - t0)
    path = Path(out) / 'jobs' / f'{key}.pkl'; tmp = path.with_suffix(f'.tmp{os.getpid()}')
    pd.to_pickle(obj, tmp); os.replace(tmp, path)
    return key, obj['seconds']


def done(path, cfg_hash):
    try:
        return pd.read_pickle(path).get('cfg_hash') == cfg_hash
    except Exception:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stage', required=True, choices=['a', 'b', 'c', 'd'])
    ap.add_argument('--protocol', default='v2', choices=['v2'])
    ap.add_argument('--dataset', default='all', choices=['all', 'crema', 'meld'])
    ap.add_argument('--scenario', default='all')
    ap.add_argument('--methods', default=None, help='default: every method of the stage')
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--tsel', default='results_e12d/full/tsel.csv')
    ap.add_argument('--T', type=float, default=None, help='smoke only')
    ap.add_argument('--meld', default=os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args(argv)
    methods = args.methods.split(',') if args.methods else [m for m, s in SPECS.items() if s['stage'] == args.stage]
    for m in methods:
        if m not in SPECS:
            raise ValueError(m)
    pairs = [p for p in PAIRS if (args.dataset in ('all', p[0])) and (args.scenario in ('all', p[1]))]
    if args.T is not None:
        if not args.smoke:
            raise ValueError('--T is for smoke runs only')
        temps = {p: args.T for p in pairs}
    else:
        temps = read_tsel(args.tsel)
    code = {f: sha256(HERE / f) for f in CODE_FILES}
    data = {ds: sha256(p) for ds, p in {'crema': str(HERE / 'crema_full_emb.npz'), 'meld': args.meld}.items()
            if ds in {p[0] for p in pairs}}
    cfg = dict(experiment='E14', stage=args.stage, protocol='v2', rounds=args.rounds, beta=BETA, u_max=U_MAX,
               audit_rounds=AUDIT_ROUNDS, fresh=FRESH, kappas=KAPPAS, anchors=ANCHOR_BUDGETS, code=code, data=data,
               temps={f'{a}_{b}': temps[(a, b)] for a, b in pairs})
    cfg['hash'] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    jobs = [(ds, sc, m, s) for ds, sc in pairs for m in methods for s in range(args.seed0, args.seed0 + args.seeds)]
    jobs.sort(key=lambda j: (j[0] != 'meld', j[1] != 'F', j[1] != 'S1'))     # longest first
    keys = [job_key(*j) for j in jobs]
    out = Path(args.out); (out / 'jobs').mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (args.resume and done(out / 'jobs' / f'{job_key(*j)}.pkl', cfg['hash']))]
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=HERE).stdout.strip()
    except OSError:
        commit = 'unknown'
    manifest = dict(config=cfg, argv=[Path(sys.argv[0]).name] + sys.argv[1:], commit=commit,
                    python=platform.python_version(), numpy=np.__version__, smoke=args.smoke, jobs_expected=keys,
                    jobs_todo=len(todo), workers=args.jobs, started=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    print(f'{len(jobs)} jobs expected, {len(todo)} to run, cfg {cfg["hash"]}', flush=True)
    work = [(j, temps[j[:2]], args.rounds, args.meld, str(out), cfg['hash']) for j in todo]
    with Pool(max(1, args.jobs), maxtasksperchild=1) as pool:
        for n, (key, sec) in enumerate(pool.imap_unordered(do_job, work), 1):
            print(f'[{n}/{len(work)}] {key} {sec:.0f}s', flush=True)
    finished = [k for k in keys if done(out / 'jobs' / f'{k}.pkl', cfg['hash'])]
    manifest.update(jobs_finished=len(finished), status='complete' if len(finished) == len(keys) else 'partial',
                    missing=[k for k in keys if k not in finished], finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    print(manifest['status'], len(finished), '/', len(keys), flush=True)


if __name__ == '__main__':
    main()
