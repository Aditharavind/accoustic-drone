"""Compare window decisions to streaming execution, including detector resets."""
from seq_eval import *
from sequential import detector
from online import DecisionState
def parity():
    rng=np.random.default_rng(65231)
    z=rng.normal(size=(100,40));z[rng.random(z.shape)<.15]=np.nan
    p=two_of_three(z)
    for i in range(len(z)):
        votes=[]
        for t,q in enumerate(z[i]):
            if not np.isfinite(q):votes=[]
            else:votes=(votes+[q])[-3:]
            assert p[i,t]==(sorted(votes)[-2] if len(votes)>1 else -np.inf)
    v=[data(DEST/'cache'/f'dynamic_{i:04}.npz') for i in range(18)]
    x={k:np.concatenate([row[k] for row in v]) for k in v[0] if k!='meta'}
    b=Temporal()
    old=Compare()
    flags=b.flags(*b.score(x))
    flags.update(old.flags(*old.score(x)))
    prior=b.old.eng.predict(x)
    count=0
    for key in flags:
        if key=='prior':continue
        d=detector(key)
        obs=dict(prior,fine=x['fine'])
        if key in ('confirm','sequence','guarded'):obs['neural']=d.verifier.encode(x['fine'],obs['pred'][...,1:])
        else:obs['margin']=margin(logits(d.reject,x['fine']))
        for i in range(len(v)):
            for j in range(3):
                state=DecisionState(d.config);emitted=False
                for t,alarm in enumerate(flags[key][i,j]):
                    y=d.update(state,2+t*.5,{k:a[i,j,t] for k,a in obs.items()})
                    assert (y['alarm'],y['alarm_onset'])==(alarm,alarm and not emitted),(key,i,j,t)
                    emitted=alarm;count+=1
    print('Batch/stream checks',count)
    store('parity',dict(updates=count,vote_checks=int(z.size)))
if __name__=='__main__':parity()
