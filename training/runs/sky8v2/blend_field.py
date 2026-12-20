"""Calibrate a blended Field rule on validation splits and generator development mixtures using exported weights."""
import sys,json
from pathlib import Path
import numpy as np
from train_hybrid import rows,measure,support,peak,D
from train_field import CFG,OUT,read,vote
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'app'))
from field_model import FieldModel

def prepare(records,model):
    data=[]
    for z,m in records:
        good=(z[...,1]>0)&(z[...,2]==0)
        b=z[...,3]>0
        raw=support(CFG,z[...,4:])
        tree=np.array([model.score(x) for x in z[...,4:].reshape(-1,17)]).reshape(b.shape)
        after=z[...,0]>m['start']
        after[0]=True
        h=b|(peak(z,CFG)>CFG['threshold'])
        data.append((good,b,raw,tree,after,h))
    return data

def values(row,w):
    ok,b,raw,tree,after,h=row
    fused=raw*(1-w)+w*tree
    s=np.where(ok,tree,-np.inf)
    # Nuisance review uses the most supportive tree score from the past second.
    a=np.pad(s,((0,0),(2,0)),constant_values=-np.inf)
    prev=a[:,1:-1]
    available=np.maximum(s,np.maximum(prev,np.where(np.isfinite(prev),a[:,:-2],-np.inf)))
    base=np.where(b,np.where(ok,available,np.inf),-np.inf)
    return base,vote(fused,ok)

def collapse(group,w):
    result=[]
    for row in group:
        ok,b,raw,tree,after,h=row
        scores=values(row,w)
        result.append([(b&after).any(1),(h&after).any(1),
                       *[np.where(after,s,-np.inf).max(1) for s in scores]])
    return [np.stack(s) for s in zip(*result)]

def stats(pack,floor,threshold):
    b,h,x,a=pack
    y=(x>floor)|(a>threshold)
    losses=((b[:,1:]&~b[:,:1])&~(y[:,1:]&~y[:,:1])).sum(0)
    return dict(reference=measure(b),hybrid=measure(h),field=measure(y),
                lost_reference=losses.tolist(),new_controls=int((~h[:,0]&y[:,0]).sum()),
                removed_controls=int((h[:,0]&~y[:,0]).sum()))

def select(groups):
    choices=[]
    for w in [.15,.3,.5,.7,.85]:
        packs=[collapse(g,w) for g in groups]
        for floor in [-100.,-3.,-2.,-1.5,-1.,-.5,0.]:
            for cut in np.arange(1.5,3.8,.05):
                reports=[stats(p,floor,cut) for p in packs]
                if any(s['field']['control']>s['hybrid']['control'] or
                       s['field']['weak']<s['hybrid']['weak'] or
                       s['field']['equal']<s['hybrid']['equal'] or
                       any(v>.05*s['reference'][k] for k,v in zip(('weak','equal'),s['lost_reference']))
                       for s in reports):continue
                merit=sum(2*s['field']['weak']+s['field']['equal']-2*s['field']['control']
                          -2*sum(s['lost_reference']) for s in reports)
                choices.append((merit,-floor,float(cut),w,reports))
    merit,neg,cut,w,reports=max(choices)
    return dict(tree_weight=w,tree_floor=-neg,threshold=cut),reports

def main():
    model=FieldModel(OUT)
    cfg,calibration=select([prepare(data,model) for data in (rows('val'),read('val'),read('generator'))])
    print('calibrated',cfg,calibration,flush=True)
    w,floor,cut=cfg.values()
    report=dict(rule=cfg,calibration=calibration)
    for name,records in [('test',rows('test')),('generator',read('generator')),('range400',read('range400'))]:
        report[name]=stats(collapse(prepare(records,model),w),floor,cut)
        print(name,report[name],flush=True)
    if (D/'recorded_scores.npz').exists():
        result={}
        with np.load(D/'recorded_scores.npz') as logs:
            for name,z in logs.items():
                row=prepare([(z[None],{'start':0})],model)[0]
                b,a=values(row,w)
                hit=(b>floor)|(a>cut)
                def first(y):return float(z[y[0],0][0]) if y.any() else None
                result[name]=[first(row[-1]),first(hit),int(hit.sum())]
        print(list(result.values()))
        report['recording_first_hybrid_field_and_field_count']=result
    # New seeds after freezing the thresholds. Source excerpts still overlap.
    for name in ('generator','range400'):
        records=[]
        for p in sorted((OUT/'confirm').glob(name+'_*.npz')):
            with np.load(p,allow_pickle=False) as f:
                records.append((f['z'],json.loads(str(f['meta']))))
        if records:
            assert len(records)==120
            report['confirm_'+name]=stats(collapse(prepare(records,model),w),floor,cut)
            print('confirm_'+name,report['confirm_'+name])
    weights=json.loads((OUT/'field.json').read_text())
    weights.update(version=2,**cfg)
    (OUT/'blended_field.json').write_text(json.dumps(weights,separators=(',',':'),allow_nan=False))
    (OUT/'blend.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
