"""Binary contract, sensor outages, causal parity and signal-level regression checks."""
from pathlib import Path
import sys
import unittest
import json

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from detect_ensemble import binary
from skyear.any_drone import features, fuse
from skyear.physics_ensemble import PhysicsEnsemble, Committee, ensemble_score
from skyear.clean_presence import DecisionState
from skyear.presence import WIN,HOP,FS
from skyear.augment import absorption_db_per_m


class Presence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg=json.loads(Path('runs/physics/config.json').read_text())
        cls.detector=PhysicsEnsemble(cls.cfg)

    def test_digest(self):
        with self.assertRaises(ValueError):
            PhysicsEnsemble(dict(self.cfg,auxiliary_sha256='bad'))

    def test_unknown(self):
        state=DecisionState(self.cfg)
        r=binary(self.detector.step(state,1.,[None]*3))
        self.assertIsNone(r['drone_present'])
        self.assertFalse(r['alarm_onset'])
        self.assertEqual(r['state'],'BLIND')
        self.assertIsNone(binary(next(self.detector.replay([np.zeros((WIN-1,9)),None,None])))['drone_present'])

    def test_binary_output(self):
        r=binary(dict(t_s=3.,state='OK',alarm=True,alarm_onset=True))
        self.assertEqual(set(r),{'drone_present','alarm_onset','t_s','state'})
        self.assertTrue(r['drone_present'])

    def test_multiple_signals(self):
        t=np.arange(WIN)/FS
        x=np.random.default_rng(6).normal(0,4,(WIN,9))
        for freq in [110,210,550,770]:
            for k in range(1,6):
                x+=80*np.cos(2*np.pi*k*freq*t[:,None])
        z=features(x)
        self.assertEqual(z.shape,(126,))
        self.assertTrue(np.isfinite(z).all())
        np.testing.assert_allclose(z,features(x*2),rtol=1e-4,atol=1e-4)

    def test_gate(self):
        a=np.array([-1.,-1.,-1.,np.nan,-1.])
        b=fuse(a,np.ones(5),np.array([0.,1.,0.,0.,0.]))
        self.assertGreater(b[0],a[0])
        self.assertEqual(b[2],a[2])
        self.assertGreater(b[4],a[4])
        self.assertTrue(np.isnan(b[3]))
        np.testing.assert_equal(fuse(a,-np.ones(5),np.zeros(5)),a)

    def test_stream_matches_replay(self):
        arr=[np.random.default_rng(i).normal(0,55,(WIN+8*HOP,9)).astype('f') for i in range(2)]+[None]
        state=DecisionState(self.cfg)
        for i,ref in enumerate(self.detector.replay(arr)):
            inputs=[None if x is None else x[i*HOP:i*HOP+WIN] for x in arr]
            live=self.detector.step(state,ref['t_s'],inputs)
            self.assertAlmostEqual(live['score'],ref['score'],places=4)
            self.assertEqual(binary(live),binary(ref))
            self.assertEqual(live['state'],'DEGRADED')

    def test_committee_integrity(self):
        with self.assertRaises(ValueError):
            Committee(dict(self.cfg,networks=self.cfg['networks'][:2]))
        with self.assertRaises(ValueError):
            Committee(dict(self.cfg,networks=[self.cfg['networks'][0]]*3))

    def test_masked_plates(self):
        x=np.ones((2,3,126),dtype='f')
        mask=np.array([[True,False,False],[False,False,False]])
        first=self.detector.committee.evidence(x,mask)
        x[~mask]=np.nan
        second=self.detector.committee.evidence(x,mask)
        np.testing.assert_equal(first,second)
        self.assertTrue(np.isfinite(first[0]) and np.isnan(first[1]))

    def test_history(self):
        a=np.full(12,-1.)
        b=np.ones(12)
        p=np.zeros(12)
        p[1]=1.
        full=ensemble_score(a,b,b*10,p,self.cfg)
        streamed=np.concatenate([ensemble_score(a[i:i+1],b[i:i+1],10*b[i:i+1],
                    p[i:i+1],self.cfg,p[max(0,i-7):i]) for i in range(12)])
        np.testing.assert_allclose(full,streamed)
        self.assertTrue(np.all(full[1:8]==a[1:8]))
        self.assertGreater(full[8],a[8])

    def test_propagation(self):
        from skyear.any_drone import propagate
        for freq in (500,2000,4000):
            x=np.sin(2*np.pi*freq*np.arange(WIN)/FS)[:,None].astype('f')
            np.testing.assert_allclose(propagate(x,10),x,atol=2e-6)
            expected=20*np.log10(50)+490*absorption_db_per_m(freq)
            actual=20*np.log10(np.linalg.norm(x)/np.linalg.norm(propagate(x,500)))
            self.assertAlmostEqual(actual,expected,places=3)


if __name__=='__main__':
    unittest.main(verbosity=2)
