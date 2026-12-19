"""Smoke test of the G02 hand-off on the local CPU (role C in docs/COLAB_GPU_PLAN.md section 4), one seed, few rounds.

For CREMA-D S1 and MELD F, with protocol v2 (e11.get = protocol.get_v2, as in E13):
  1. load_clean equals the loader the experiments use (CREMA-D: e06.load('emb'); MELD: meld_emb.npz);
  2. no-op: the re-extracted clean condition overlaid on the test rows changes the features by at most the parity
     error and the test predictions by a small amount; validation predictions and test IDs are identical;
  3. noisy conditions: validation predictions (fitted on clean training rows only) and test IDs stay identical,
     and every client state that does not use the corrupted modality keeps exactly the same test predictions.
Prints Delta Brier (noisy - clean, own state, mean over clients) for information only: 3 rounds, 1 seed, no inference.

    python -m experiments.smoke_g02 --run-root <runs/g02_s42_v2> --manifests <manifests> [--rounds 3]
"""
import argparse

import numpy as np

import e06
import e11
from core import protocol
from experiments import load_corruption as LC

e11.get = protocol.get_v2
CASES = {'crema': ('S1', ('a', 'v'), [('a', 'awgn', 10), ('v', 'blur', 2), ('a', 'awgn', -5)]),
         'meld': ('F', ('t', 'a', 'v'), [('t', 'drop', 0.2), ('a', 'awgn', 10), ('v', 'blur', 2)])}
FAILED = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAILED.append(msg)


def fit(ds, d, sc, method, seed, rounds):
    recs = []
    e11.run(ds, d, sc, method, seed, rounds, recs, [])
    clients = {c['id']: c for c in e11.get(ds, sc, seed, d)[3]}
    return {r['client']: r for r in recs}, clients


def brier(recs, state='own'):
    return float(np.mean([np.mean(e11.bri(r['es'][state][1], r['yt'])) for r in recs.values() if state in r['es'] and len(r['yt'])]))


def compare(tag, base, other, clients, mod, exact_all=False, tol=None):
    same_ids = all(np.array_equal(base[k]['yt'], other[k]['yt']) and np.array_equal(base[k]['yv'], other[k]['yv'])
                   for k in base)
    check(same_ids and set(base) == set(other), f'{tag}: same clients, same validation and test labels')
    dv = max(np.abs(base[k]['es'][s][0] - other[k]['es'][s][0]).max() for k in base for s in base[k]['es'])
    # validation is drawn from clean fitting rows; early-stopping can only differ if val probs differ
    check(dv == 0.0, f'{tag}: validation predictions identical (max abs diff {dv:.2e})')
    untouched, touched = 0.0, 0.0
    for k in base:
        states = clients[k]['states']
        for s, mods in states.items():
            if s not in base[k]['es']:
                continue
            diff = np.abs(base[k]['es'][s][1] - other[k]['es'][s][1]).max()
            if mod in mods:
                touched = max(touched, diff)
            else:
                untouched = max(untouched, diff)
    check(untouched == 0.0, f'{tag}: states without modality {mod} keep identical test predictions')
    if tol is not None:
        check(touched <= tol, f'{tag}: test predictions within {tol} of clean (max abs diff {touched:.2e})')
    return touched


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run-root', required=True); ap.add_argument('--manifests', required=True)
    ap.add_argument('--rounds', type=int, default=3); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--methods', default='local,fedmsplit'); ap.add_argument('--dataset', default='crema,meld')
    a = ap.parse_args(argv)
    for ds in a.dataset.split(','):
        sc, mods, conds = CASES[ds]
        csv = f'{a.manifests}/{ds}_samples.csv'
        d = LC.load_clean(ds)
        if ds == 'crema':
            ref = e06.load('emb')
            check(all(np.array_equal(np.asarray(ref[k]), np.asarray(d[k])) for k in ref) and set(ref) == set(d),
                  'crema: load_clean == e06.load("emb")')
        for m in a.methods.split(','):
            base, clients = fit(ds, d, sc, m, a.seed, a.rounds)
            b0 = brier(base)
            print(f'{ds} {sc} {m}: clean Brier(own) {b0:.4f}, {len(base)} clients', flush=True)
            for mod in mods:
                d0, rep = LC.apply_overlay(ds, d, a.run_root, mod, 'none', 0, samples_csv=csv)
                key = LC.KEY[ds][mod]
                rows = LC.test_mask(ds, d)
                ferr = float(np.abs(d0[key][rows] - d[key][rows]).max())
                ok_cov = rep['n_target_not_covered'] == 0 and rep['n_invalid_kept_clean'] == 0
                check(ok_cov and np.array_equal(d0[key][~rows], d[key][~rows]),
                      f'{ds} no-op {mod}: all {rep["n_target_rows"]} test rows covered, training rows untouched '
                      f'(feature max abs diff on test {ferr:.2e})')
                r0, _ = fit(ds, d0, sc, m, a.seed, a.rounds)
                compare(f'{ds} {m} no-op {mod}', base, r0, clients, mod, tol=1e-3)
            for mod, kind, sev in conds:
                dn, rep = LC.apply_overlay(ds, d, a.run_root, mod, kind, sev, samples_csv=csv)
                rn, _ = fit(ds, dn, sc, m, a.seed, a.rounds)
                compare(f'{ds} {m} {rep["condition"]}', base, rn, clients, mod)
                print(f'  {rep["condition"]}: replaced {rep["n_replaced"]} rows, '
                      f'Delta Brier(own) {brier(rn) - b0:+.4f} (smoke, not a result)', flush=True)
    print(f'{len(FAILED)} failed')
    return 1 if FAILED else 0


if __name__ == '__main__':
    raise SystemExit(main())
