"""Check causal fusion, transition handling and exact agreement with the training vote rule."""
from pathlib import Path
from collections import deque
import os,sys,unittest
from unittest.mock import patch
import numpy as np
BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE/'app'),str(BASE/'training/runs/sky8v2')]
from hybrid import Fusion
from refine import signals
class FakeChange:
    def reset(self):pass
    def step(self,x):return (0,0,0)
def machine(traffic=False):
    obj=Fusion.__new__(Fusion)
    obj.config=dict(votes=2,threshold=1.,support_floor=0.)
    obj.history=deque(maxlen=3);obj.recent=deque(maxlen=3);obj.votes=deque(maxlen=3)
    obj.changes=FakeChange();obj.traffic=traffic
    obj.reset()
    return obj

def frame(f,t,s=2.,b=False,v=False,ok=True):
    row=dict(whine_score=.9 if ok else None,state='OK' if ok else 'BLIND',
             drone_present=b if ok else None,traffic_veto=v,alarm_onset=False)
    with patch('hybrid.support',return_value=s):
        f.update(row,([0.,0.,0.],None,0.,0.),t)
    return row

class TestFusion(unittest.TestCase):
    def test_clean_history(self):
        f=machine()
        self.assertFalse(frame(f,.5)['drone_present'])
        self.assertTrue(frame(f,1)['alarm_onset'])
        self.assertFalse(frame(f,1.5)['alarm_onset'])
        self.assertIsNone(frame(f,2.,ok=False)['drone_present'])
        self.assertFalse(frame(f,2.5)['drone_present'])
        self.assertFalse(frame(f,4.)['drone_present'])
        self.assertFalse(frame(f,4.5,v=True)['drone_present'])
        self.assertFalse(frame(f,5.)['drone_present'])
        self.assertTrue(frame(f,5.5)['drone_present'])
    def test_reference_and_traffic(self):
        self.assertTrue(frame(machine(),2.,s=-2.,b=True)['drone_present'])
        self.assertFalse(frame(machine(True),2.,s=-2.,b=True)['drone_present'])
    def test_parity(self):
        rng=np.random.default_rng(399)
        z=np.zeros((1,250,21))
        z[0,:,0]=2+np.arange(250)*.5
        z[0,:,1]=1
        z[0,:,2]=rng.random(250)<.18
        z[0,:,3]=(rng.random(250)<.36)&(z[0,:,2]==0)
        z[0,:,4]=rng.uniform(-2.,3.,250)
        for traffic in (False,True):
            f=machine(traffic)
            with patch('train_hybrid.support',side_effect=lambda cfg,x:x[...,0]),patch('refine.support',side_effect=lambda cfg,x:x[...,0]):
                b,e,ok,s=signals(z,f.config)
            expected=e|(b&((s>0.) if traffic else True))
            live=[frame(f,r[0],r[4],bool(r[3]),bool(r[2]))['drone_present'] for r in z[0]]
            np.testing.assert_array_equal(live,expected[0])
if __name__=='__main__':unittest.main()
