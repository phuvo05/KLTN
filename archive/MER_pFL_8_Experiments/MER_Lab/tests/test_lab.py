import shutil, subprocess, tempfile, unittest
from pathlib import Path
import numpy as np
from run import options, evaluate, synthetic, prepare
from src.core import policies,prior,reliability
from crema import convert
from extract import extract

class Lab(unittest.TestCase):
    def setUp(self):
        self.d=synthetic(1)
        self.args=options(['--rounds','2'])
    def rows(self):
        return list(evaluate(self.d,self.args,1))
    def test_no_target_label_leakage(self):
        test=prepare(self.d,1)[-1]
        m=np.isin(self.d['client'],test)&(self.d['split']==2)
        before=self.rows()
        self.d['y'][m]=(self.d['y'][m]+1)%4
        after=self.rows()
        self.assertEqual([r['alpha'] for r in before],[r['alpha'] for r in after])
        self.assertTrue(any(x['brier']!=y['brier'] for x,y in zip(before,after)))
    def test_roles(self):
        groups=prepare(self.d,1)[-3:]
        self.assertEqual(len(set(np.concatenate(groups))),sum(map(len,groups)))
    def test_masks(self):
        self.d=synthetic(2,3)
        rows=self.rows()
        self.assertEqual(len(rows),8*7*13)
        self.assertTrue(all(0<=r['brier']<=2 and 0<=r['accuracy']<=1 for r in rows))
    def test_risk(self):
        rng=np.random.default_rng(42)
        a,b=rng.random((2,3,8))
        ref=prior([rng.normal(size=(3,8)) for _ in range(12)])
        t=policies(a,b,ref,0)
        np.testing.assert_allclose(t['SafeBayes'],t['JointEB'])
        self.assertTrue((policies(a,b,ref,2)['SafeBayes']<=t['JointEB']).all())
    def test_minimax(self):
        rng=np.random.default_rng(3)
        for _ in range(40):
            a=rng.random((3,8))
            b=rng.normal(size=(3,8))
            t=policies(a,b,prior([2*b-a,2*b-a]))['WorstMask']
            self.assertTrue((2*b.mean(1)*t-a.mean(1)*t*t>=-1e-12).all())
    def test_noise_only_modality_zero(self):
        before=self.rows()
        self.args.scenario='noise'
        after=self.rows()
        for r,t in zip(before,after):
            if r['mask']=='1':
                self.assertAlmostEqual(r['brier'],t['brier'])
    def test_drift_is_online(self):
        p=np.random.default_rng(2).dirichlet([1,1],(2,12))
        fn=lambda:reliability(p[:,:4],np.eye(2)[[0,1,0,1]],p[:,4:])[1]
        old=fn()
        p[:,8:]=.5
        np.testing.assert_allclose(old[:,:5],fn()[:,:5])
    def test_bad_role(self):
        self.d['heldout']=np.zeros(len(self.d['y']))
        self.d['heldout'][1]=1
        with self.assertRaises(ValueError):
            self.rows()
    def test_crema(self):
        with tempfile.TemporaryDirectory() as tmp:
            names=[f'{i}_S{j}_{k}_XX' for i in range(10) for j in range(12)
                   for k in ['ANG','DIS','FEA','HAP','NEU','SAD']]
            x=np.ones((len(names),5))
            np.savez(tmp+'/f.npz',names=names,audio=x,video=x)
            convert(tmp+'/f.npz',tmp+'/d.npz',42)
            with np.load(tmp+'/d.npz') as z:
                self.d=dict(z)
            self.assertEqual(len(self.rows()),3*3*13)
    @unittest.skipUnless(shutil.which('ffmpeg'),'optional FFmpeg')
    def test_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            for source,ext in [('sine=frequency=440','wav'),('testsrc2=size=64x64','avi')]:
                subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i',source,'-t','1',
                                str(Path(tmp)/('clip.'+ext))],check=True)
            extract(tmp,tmp,tmp+'/f.npz')
            with np.load(tmp+'/f.npz') as d:
                self.assertEqual(d['video'].shape,(1,512))
                self.assertEqual(d['audio'].shape,(1,64))
