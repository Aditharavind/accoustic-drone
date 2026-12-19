"""Diagnostic only. Vary validation operating point. Never select cutoffs on test scores."""
from sequence_test import *
net,cfg=restore()
control,_=restore(D/'no_context')
prior=Heads(['mlp','transformer'])
x,m=read_groups(0,20)
v,_=read_groups(20,40)
cal=predict(net,prior,v,control)
test=predict(net,prior,x,control)
mask=np.array([r['active'] for r in m])>=.25
out={}
for key,a in test.items():
    out[key]=[]
    for q in [.01,.02,.04,.08]:
        t=np.quantile(np.sort(cal[key],axis=-1)[:,0,-3],1-q)
        ctrl=(a[:,0]>t).sum(1)>=3
        far=((mask&(a[:,1]>t)).sum(1)>=3)&~ctrl
        near=((mask&(a[:,2]>t)).sum(1)>=3)&~ctrl
        out[key].append(dict(validation_fraction=q,threshold=float(t),alerts=int(ctrl.sum()),far=int(far.sum()),near=int(near.sum())))
    print(key,[(r['alerts'],r['far']) for r in out[key]])
(D/'sweep.json').write_text(json.dumps(out,indent=1))
