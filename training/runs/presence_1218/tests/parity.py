"""Each threshold path must agree with batch metrics including alarm onsets."""
from verify import *
x,meta=load_batch(ROOT,'fresh',0,10)
b=Trial()
a,good,z=b.score(x)
expected=flags(a,good,z,read(ROOT/'settings.json'))
for profile in names:
    model=Detector(profile)
    v=dict(model.eng.predict(x),fine=x['fine'],margin=margin(logits(model.reject,x['fine'])))
    n=0
    for i,q in np.ndindex(a.shape[:2]):
        state=DecisionState(model.config)
        prev=False
        for j,flag in enumerate(expected[profile][i,q]):
            row=model.update(state,2+.5*j,{k:val[i,q,j] for k,val in v.items()})
            assert row['alarm']==flag and row['baseline']==a[i,q,j] and row['alarm_onset']==(flag and not prev),(profile,i,q,j,row)
            prev=flag
            n+=1
    print(profile,n,'decisions verified')
