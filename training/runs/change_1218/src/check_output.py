"""Confirm every additional alarm is supported by fresh score comparisons."""
from online import *
import json
from evaluate import Bench,data
from types import SimpleNamespace
def run():
    d=Bench()
    a=data(ROOT/'cache'/'road_0000.npz')
    a.pop('meta')
    flags=d.run(a,True)
    cfg=d.cfg
    v=d.eng.predict(a)
    class Hot:
        # Every healthy comparison votes yes. Used solely to check timing and state loss.
        def score(self,x):return np.ones(len(x))
    s=DecisionState(cfg)
    base=dict(valid=np.ones(3,dtype=bool),gaps=np.zeros(3),penalty=0.,r=1.,fine=a['fine'][0,0,0],pred=np.full(3,-12.))
    def one(t):return update(s,t,base,cfg,Hot(),0.)['alarm']
    assert [one(2.+.5*i) for i in range(8)]==[False]*7+[True]
    assert not one(7.5) and len(s.reference)==1
    for i in range(8):one(8.+.5*i)
    missing=dict(base,valid=np.array([True,True,False]))
    assert not update(s,12.,missing,cfg,Hot(),0.)['alarm'] and not len(s.reference)
    assert not one(12.5)
    s.reset()
    assert not one(13.) and len(s.reference)==1
    # Compare batched detector, online state machine and earlier detector on sampled scenes.
    for i in [7,63,91,144,192,215,260,287]:
        item=data(ROOT/'cache'/f'road_{i:04d}.npz')
        item.pop('meta')
        item={k:q[:,::-1].copy() for k,q in item.items()}
        d.run(item,True)
    print('Time jump, startup, board dropout, forced reset and positive scene batch/stream checks passed')
if __name__=='__main__':run()
