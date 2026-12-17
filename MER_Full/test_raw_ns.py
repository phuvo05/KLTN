"""Run from MER_Full after applying the patch. No real dataset required."""
import numpy as np
import e12
from unittest.mock import patch
for stem,mode in [('raw','raw'),('ceb','global'),('donor','donor')]:
    for suffix in ['', '_ns']:
        assert e12.variant_mode(stem+suffix)==mode
try:
    e12.variant_mode('raww')
except ValueError:
    pass
else:
    raise AssertionError('typo accepted')
rng=np.random.default_rng(927)
n=8*60
data={'sid':np.repeat(np.arange(8),60),'level':np.repeat('XX',n),
      'phrase':np.tile(np.repeat(['MTI','DFA','IOM','IWW','ITH'],12),8),
      'a':rng.normal(size=(n,9)), 'b':rng.normal(size=(n,10)), 'y':np.arange(n)%6}
def trial(v,T):
    records=[]
    with patch.object(e12,'shrink',wraps=e12.shrink) as fn:
        e12.run('crema',data,'S1',v,T,0,4,records,[])
        assert all(x.args[1]=='raw' for x in fn.call_args_list)
    return records
for T in [0,.003,.03]:
    a,b=trial('raw',T),trial('raw_ns',T)
    assert len(a)==len(b)==8
    for u,v in zip(a,b):
        assert u['best_round']==v['best_round']
        for split in [0,1]:
            np.testing.assert_allclose(u['es']['own'][split],v['es']['own'][split],atol=1e-12)
    different=any(not np.allclose(u['es']['miss_v'][1],v['es']['miss_v'][1]) for u,v in zip(a,b))
    if T > 0: assert different
    print("PASS",T,"different under missing:",different)
