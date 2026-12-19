"""Select a conservative nuisance gate using validation scenes and no test examples."""
import json,itertools
from pathlib import Path
import numpy as np
from train_hybrid import D,rows,measure,peak,support

def signals(z,cfg):
    base=(z[...,3]>0)
    ok=(z[...,1]>0)&(z[...,2]==0)
    extra=peak(z,cfg)>cfg['threshold']
    evidence=support(cfg,z[...,4:])
    # Support can precede the smoothed reference decision by one second.
    prev=np.pad(np.where(ok,evidence,-np.inf),((0,0),(2,0)),constant_values=-np.inf)
    a,b,c=np.moveaxis(np.lib.stride_tricks.sliding_window_view(prev,3,axis=-1),-1,0)
    before=np.pad(ok,((0,0),(1,0)))[:,:-1]
    available=np.maximum(c,np.maximum(b,np.where(before,a,-np.inf)))
    return base,extra,ok,available
def summarize(records,cfg):
    b=[];s=[];e=[]
    for z,m in records:
        orig,extra,ok,support=signals(z,cfg)
        keep=(z[...,0]>m['start'])
        keep[0]=True
        b.append((orig&keep).any(1))
        s.append(np.where(orig&keep,np.where(ok,support,np.inf),-np.inf).max(1))
        e.append((extra&keep).any(1))
    return np.stack(b),np.stack(s),np.stack(e)
def run(rows,cfg,cut):
    b,s,e=rows
    y=(s>cut)|e
    return dict(baseline=measure(b),hybrid=measure(y),added_controls=int((~b[:,0]&y[:,0]).sum()),removed_controls=int((b[:,0]&~y[:,0]).sum()),lost=((b[:,1:]&~b[:,:1])&~(y[:,1:]&~y[:,:1])).sum(0).tolist())
def review(cfg):
    report={}
    with np.load(D/'recorded_scores.npz') as data:
        for key,z in data.items():
            b,e,ok,s=signals(z[None],cfg)
            new=(b&(~ok|(s>cfg['support_floor'])))|e
            first=lambda x:float(z[np.argmax(x),0]) if x.any() else None
            report[key]=[len(z),int(b.sum()),int(new.sum()),first(b),first(new)]
    return report
def main():
    cfg=json.loads((D/'hybrid.json').read_text())
    val=summarize(rows('val'),cfg)
    options=[]
    n=measure(val[0])
    for cut in np.arange(-5.,.1,.1):
        met=run(val,cfg,cut)
        a=met['hybrid']
        if met['lost'][0]>.05*n['weak'] or met['lost'][1]>.05*n['equal']:continue
        priority=2*a['weak']+a['equal']-3*a['control']-1.5*sum(met['lost'])
        options.append((priority,float(cut),met))
    _,cut,valstat=max(options,key=lambda r:(r[0],-r[1]))
    cfg['support_floor']=cut
    cfg['screen_validation']=valstat
    (D/'final.json').write_text(json.dumps(cfg,indent=2))
    test=rows('test')
    result=run(summarize(test,cfg),cfg,cut)
    study=dict(test=result,field=review(cfg) if (D/"recorded_scores.npz").exists() else {},by_kind={k:run(summarize([(z,m) for z,m in test if m['kind']==k],cfg),cfg,cut) for k in sorted({m['kind'] for z,m in test})})
    print('cut',cut,valstat)
    print('test',result)
    print('field',list(study['field'].values()))
    (D/'screen.json').write_text(json.dumps(study,indent=2))
if __name__=='__main__':main()
