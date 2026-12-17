"""E12e: donor-pool controls, 2^4 factorial on protocol v1.

Factors (one config = self.pool.weighting.context):
  self      include | exclude   include: recipient i is a candidate for its own block with utility exactly 0
  pool      full | block        full: donor holds every modality the recipient owns; block: donor holds m.
                                The pool depends only on (i, m), so it is the same in every state s (context
                                comparisons never mix pool and scoring).
  weighting top5_equal | softmax  top5_equal: the min(5, K) highest-utility donors, equal weights, ties to the lower
                                client index (stable sort); softmax: softmax(U/T), T = the finite positive T chosen
                                on validation for raw in E12d, per dataset/scenario (shared by all 16 configs).
  context   on | off            on: utilities of state s (raw); off: own-state utilities for every state (raw_ns).
Same block-replacement utility as E12 (Brier, at most 500 fit samples, paired over the same samples for every donor).
exclude.block.softmax.on == E12d raw at that T and exclude.block.softmax.off == E12d raw_ns (checked by the tests).
Where every client owns every modality (CREMA-D S1, MELD F) full == block; those configs are run once and the
duplicates are recorded as aliases in the manifest instead of being re-run.

Usage (from MER_Full/):
  python -m experiments.e12e_factorial --dataset crema --scenario S2 --seeds 1 --rounds 3 --smoke --out results_e12e/smoke
  python -m experiments.e12e_factorial --dataset all --scenario all --seeds 5 --rounds 50 --resume --jobs 8 \
      --tsel results_e12d/full/tsel.csv --out results_e12e/full
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from core.weights import donor_weights, entropy, n_eff
from e11 import bri, get, probs
from e12 import BETA, U_MAX, ctx_logits, snap, utilities
from experiments.e12d_temperature import PAIRS, load, sha256

HERE = Path(__file__).resolve().parent.parent
FACTORS = dict(self=('include', 'exclude'), pool=('full', 'block'), weighting=('top5_equal', 'softmax'),
               context=('on', 'off'))
CONFIGS = ['.'.join(x) for x in itertools.product(*FACTORS.values())]
CODE_FILES = ['e06.py', 'e10.py', 'e11.py', 'e12.py', 'core/weights.py', 'experiments/e12e_factorial.py']
TOPK = 5


def parse(cfg):
    parts = cfg.split('.')
    if len(parts) != 4 or any(p not in FACTORS[f] for p, f in zip(parts, FACTORS)):
        raise ValueError(f'bad E12e config {cfg!r}')
    return dict(zip(FACTORS, parts))


def topk_equal(u, k=TOPK):
    ok = np.flatnonzero(~np.isnan(u))
    if not len(ok):
        return None
    order = ok[np.argsort(-u[ok], kind='stable')]
    a = np.zeros(len(u)); a[order[:min(k, len(ok))]] = 1.0 / min(k, len(ok))
    return a


def pool_utility(u, i, m, own_mods, mods_of, f):
    """Apply the pool and self factors to a utility row (nan = not in the pool)."""
    u = u.copy()
    if f['pool'] == 'full':
        u[[not set(own_mods) <= set(mj) for mj in mods_of]] = np.nan
    if f['self'] == 'include':
        u[i] = 0.0            # replacing block m by the recipient's own block changes nothing
    return u


def run(dataset, d, scenario, cfg, T, seed, rounds, recs, curve, diag):
    f = parse(cfg)
    if f['weighting'] == 'softmax' and not (0 < T < math.inf):
        raise ValueError('softmax needs a finite positive T')
    D, MODS, C, clients, dims = get(dataset, scenario, seed, d)
    sub = np.random.default_rng(3000 + seed)
    for c in clients:
        if not len(c['yv']):
            c['states'] = {'own': c['mods']}
        ix = sub.permutation(len(c['y']))[:U_MAX]
        c['ux'] = {m: c['x'][m][ix] for m in MODS}; c['uy'] = c['y'][ix]
    rng = np.random.default_rng(seed)
    K = len(clients)
    zero = lambda: {m: np.zeros((C, dims[m])) for m in MODS}  # noqa: E731
    P = [{s: zero() for s in c['states']} for c in clients]
    has = {m: np.array([m in c['mods'] for c in clients]) for m in MODS}
    mods_of = [c['mods'] for c in clients]
    best = [dict(val=np.inf, round=0, snap=None) for _ in clients]
    name = cfg
    for t in range(1, rounds + 1):
        new = []
        for k, c in enumerate(clients):
            w, _ = D.local_train(P[k]['own'], c['x'], c['y'], c['mods'], rng)
            full = zero(); full.update(w); new.append(full)
        Ut = {k: v[0] for k, v in utilities(clients, new, has, MODS).items()}
        for i, c in enumerate(clients):
            for s, ctx in c['states'].items():
                src = s if f['context'] == 'on' else 'own'
                agg = zero()
                for m in ctx:
                    u = Ut[(i, src, m)] if (i, src, m) in Ut else Ut[(i, 'own', m)]
                    u = pool_utility(u, i, m, c['mods'], mods_of, f)
                    a = topk_equal(u) if f['weighting'] == 'top5_equal' else donor_weights(u, T)
                    kk = int((~np.isnan(u)).sum())
                    if len(c['yv']):
                        diag.append((t, c['id'], s, m, kk, n_eff(a), entropy(a, kk), a is None,
                                     float(a[i]) if a is not None else np.nan))
                    if a is None:
                        agg[m] = new[i][m]; continue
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


def all_full(dataset, d, scenario):
    *_, clients, _ = get(dataset, scenario, 0, d)
    return len({c['mods'] for c in clients}) == 1


def canonical(cfg, full_equals_block):
    return cfg.replace('.full.', '.block.') if full_equals_block else cfg


def job_key(ds, sc, cfg, seed):
    return f'{ds}_{sc}_{cfg}_s{seed}'


def read_tsel(path):
    t = pd.read_csv(path)
    t = t[(t.variant == 'raw') & t.chosen_finite]
    out = {(r.dataset, r.scenario): float(r['T']) for _, r in t.iterrows()}
    for k, v in out.items():
        if not 0 < v < math.inf:
            raise ValueError(f'{k}: E12d chosen T {v} is not finite positive')
    return out


def do_job(arg):
    (ds, sc, cfg, seed), T, rounds, meld, out, cfg_hash = arg
    key = job_key(ds, sc, cfg, seed)
    t0 = time.time(); recs, curve, diag = [], [], []
    run(ds, load(ds, meld), sc, cfg, T, seed, rounds, recs, curve, diag)
    diag = pd.DataFrame(diag, columns=['round', 'client', 'state', 'mod', 'K', 'n_eff', 'H', 'fallback', 'w_self'])
    for c in ('client', 'state', 'mod'):
        diag[c] = diag[c].astype(str).astype('category')
    for c in ('n_eff', 'H', 'w_self'):
        diag[c] = diag[c].astype('float32')
    obj = dict(key=key, cfg_hash=cfg_hash, job=dict(dataset=ds, scenario=sc, config=cfg, T=T, seed=seed),
               recs=recs, curve=curve, diag=diag, seconds=time.time() - t0)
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
    ap.add_argument('--dataset', default='all', choices=['all', 'crema', 'meld'])
    ap.add_argument('--scenario', default='all')
    ap.add_argument('--configs', default='all')
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--tsel', default='results_e12d/full/tsel.csv')
    ap.add_argument('--T', type=float, default=None, help='smoke only: fixed softmax T instead of --tsel')
    ap.add_argument('--meld', default=os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz'))
    ap.add_argument('--out', default='results_e12e/full')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args(argv)
    configs = CONFIGS if args.configs == 'all' else args.configs.split(',')
    for c in configs:
        parse(c)
    if len(set(configs)) != len(configs):
        raise ValueError('duplicate configs')
    pairs = [p for p in PAIRS if (args.dataset in ('all', p[0])) and (args.scenario in ('all', p[1]))]
    if args.T is not None:
        if not args.smoke:
            raise ValueError('--T is for smoke runs; full runs take T from E12d validation (--tsel)')
        temps = {p: args.T for p in pairs}
    else:
        temps = read_tsel(args.tsel)
    code = {f: sha256(HERE / f) for f in CODE_FILES}
    data = {ds: sha256(p) for ds, p in {'crema': str(HERE / 'crema_full_emb.npz'), 'meld': args.meld}.items()
            if ds in {p[0] for p in pairs}}
    cfg = dict(experiment='E12e', protocol='v1', rounds=args.rounds, beta=BETA, u_max=U_MAX, topk=TOPK, code=code,
               data=data, temps={f'{a}_{b}': temps[(a, b)] for a, b in pairs})
    cfg['hash'] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    jobs, aliases = [], {}
    for ds, sc in pairs:
        same = all_full(ds, load(ds, args.meld), sc)
        for c in configs:
            can = canonical(c, same)
            if can != c:
                aliases[f'{ds}_{sc}_{c}'] = can
                if can in configs:
                    continue
            for seed in range(args.seed0, args.seed0 + args.seeds):
                jobs.append((ds, sc, can, seed))
    keys = [job_key(*j) for j in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate job keys')
    out = Path(args.out); (out / 'jobs').mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (args.resume and done(out / 'jobs' / f'{job_key(*j)}.pkl', cfg['hash']))]
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=HERE).stdout.strip()
    except OSError:
        commit = 'unknown'
    manifest = dict(config=cfg, argv=sys.argv, commit=commit, python=platform.python_version(), numpy=np.__version__,
                    smoke=args.smoke, configs=configs, aliases=aliases, jobs_expected=keys, jobs_todo=len(todo),
                    started=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    print(f'{len(jobs)} jobs expected ({len(aliases)} aliased configs), {len(todo)} to run, cfg {cfg["hash"]}',
          flush=True)
    if args.dry_run:
        return
    work = [(j, temps[j[:2]], args.rounds, args.meld, str(out), cfg['hash']) for j in todo]
    with Pool(max(1, args.jobs)) as pool:
        for n, (key, sec) in enumerate(pool.imap_unordered(do_job, work), 1):
            print(f'[{n}/{len(work)}] {key} {sec:.0f}s', flush=True)
    finished = [k for k in keys if done(out / 'jobs' / f'{k}.pkl', cfg['hash'])]
    manifest.update(jobs_finished=len(finished), status='complete' if len(finished) == len(keys) else 'partial',
                    finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    print(manifest['status'], len(finished), '/', len(keys), flush=True)


if __name__ == '__main__':
    main()
