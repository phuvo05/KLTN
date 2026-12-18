"""Tests for core.stats. Run from MER_Full/: python -m tests.test_stats"""
import sys

import numpy as np

from core.stats import holm, paired_test

FAILED = []


def check(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        FAILED.append(name)


rng = np.random.default_rng(1)
d = rng.normal(-.02, .01, 60)
r = paired_test(d, B=4000)
check('mean is client mean', np.isclose(r['mean'], d.mean()))
check('clear effect: CI excludes 0, p is the Monte Carlo floor', r['hi'] < 0 and np.isclose(r['p'], 1 / 4001))
z = rng.normal(0, .01, 60); z -= z.mean()
check('zero-mean delta: p close to 1', paired_test(z, B=4000)['p'] > .9)
check('singleton clusters == no clusters', paired_test(d, clusters=np.arange(60), B=2000, seed=3) ==
      paired_test(d, B=2000, seed=3))
# 6 clusters, all clients of a cluster share one sign -> at most 2^6 sign patterns -> p >= 2/64
cl = np.repeat(np.arange(6), 10); dd = np.repeat(rng.choice([-1, 1], 6) * .01 + .0, 10) - .02
rc = paired_test(dd, clusters=cl, B=4000)
check('clustered sign-flip is coarser than client-level (p >= 2/64 floor)', rc['p'] >= 2 / 64 - .01
      and rc['n_clusters'] == 6)
check('n and n_clusters reported', rc['n'] == 60)
check('Holm matches hand calculation', np.allclose(holm([.01, .04, .03, .005]), [.03, .06, .06, .02]))
check('Holm keeps order and caps at 1', np.allclose(holm([.5, .9]), [1, 1]))
try:
    paired_test([.1, np.nan]); check('NaN rejected', False)
except ValueError:
    check('NaN rejected', True)
# exact sign-flip (G <= 12)
from core.stats import exact_signflip_p
cl6 = np.repeat(np.arange(6), 3); same = np.repeat([.01, .02, .015, .03, .01, .02], 3)
r6 = paired_test(same, clusters=cl6)
check("exact: 6 clusters of one sign -> p = 2/64 = 0.03125", r6["p_method"] == "exact" and r6["p"] == 2 / 64)
check("exact: all deltas 0 -> p = 1", paired_test(np.zeros(12), clusters=np.repeat(np.arange(6), 2))["p"] == 1.0)
mix = np.array([.03, -.01, .02, .02, -.005, .01]); sums = mix
brute = np.mean([abs(np.dot(sg, sums)) >= abs(sums.sum()) - 1e-15 for sg in __import__("itertools").product([-1, 1], repeat=6)])
check("exact p equals brute-force enumeration (mixed signs)", np.isclose(exact_signflip_p(sums, 6), brute))
check("G > 12 stays Monte Carlo", paired_test(d, B=2000)["p_method"] == "monte_carlo")
check("exact uses the actual G of the contrast", paired_test(same[:9], clusters=cl6[:9])["n_clusters"] == 3 and paired_test(same[:9], clusters=cl6[:9])["p"] == 2 / 8)
print('FAILED:', FAILED if FAILED else 'none'); sys.exit(1 if FAILED else 0)
