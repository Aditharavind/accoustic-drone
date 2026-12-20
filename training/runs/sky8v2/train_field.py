"""Fit a portable gradient boosted classifier on frozen scores. Select on calibration only."""
from pathlib import Path
import json
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from train_hybrid import D,rows,peak,measure

OUT=D.parent/'field400'
CONFIG=D/'final.json'
if not CONFIG.exists():
    CONFIG=Path(__file__).resolve().parents[3]/'app'/'hybrid.json'
CFG=json.loads(CONFIG.read_text())

def read(split):
    result=[]
    for path in sorted(OUT.glob(split+'_*.npz')):
        with np.load(path, allow_pickle=False) as f:
            z=f['z']
            assert np.isfinite(z).all()
            result.append((z,json.loads(str(f['meta']))))
    return result

def fit(records):
    x=[];y=[];w=[]
    for z,m in records:
        # Exclude transient entry windows and extremely quiet distant positives
        # from full weighting. Each control is used, including mechanical noise.
        keep=(z[0,:,0]>=m['start']+1.5)&(z[:,:,1]>0).all(0)
        if not keep.any():continue
        a=z[:,keep,4:]
        x.extend(a.reshape(-1,17))
        y.extend(np.repeat([0,1,1],a.shape[1]))
        weak=.12 if m.get('fixed_source') and m['path_m']>=300 else .75
        w.extend(np.repeat([2,weak,1],a.shape[1])/a.shape[1])
    model=GradientBoostingClassifier(n_estimators=100,max_depth=3,min_samples_leaf=50,
              learning_rate=.075,subsample=.9,random_state=2012)
    model.fit(x,y,sample_weight=w)
    return model

def export(model):
    forest=[]
    for learner in model.estimators_[:,0]:
        q=learner.tree_
        forest.append([[int(q.feature[i]),float(q.threshold[i]),int(q.children_left[i]),
                      int(q.children_right[i]),float(q.value[i,0,0]*model.learning_rate)]
                      for i in range(q.node_count)])
    return dict(bias=float(np.log(model.init_.class_prior_[1]/model.init_.class_prior_[0])),trees=forest)

def vote(score,ok):
    s=np.where(ok,score,-np.inf)
    prev=np.pad(s,((0,0),(2,0)),constant_values=-np.inf)
    return np.minimum(s,np.maximum(prev[:,1:-1],np.where(np.isfinite(prev[:,1:-1]),prev[:,:-2],-np.inf)))

def summarize(records,model):
    # Preserve all reference hits. Only the extra vote changes.
    cache=[];scores=model.decision_function(np.concatenate([z[:,:,4:].reshape(-1,17) for z,m in records]))
    j=0
    for z,m in records:
        n=z.shape[0]*z.shape[1]
        s=scores[j:j+n].reshape(z.shape[:2]); j+=n
        valid=(z[...,1]>0)&(z[...,2]==0)
        after=z[...,0]>m['start'];after[0]=True
        base=(z[...,3]>0)&after
        hybrid=base|((peak(z,CFG)>CFG['threshold'])&after)
        strength=np.where(after,vote(s,valid),-np.inf).max(1)
        cache.append((base.any(1),hybrid.any(1),strength))
    return [np.stack(a) for a in zip(*cache)]

def metrics(data,threshold):
    b,h,v=data
    y=b|(v>threshold)
    def stats(q):
        return dict(**measure(q),raw=q[:,1:].sum(0).tolist())
    return dict(reference=stats(b),hybrid=stats(h),field=stats(y),
                new_controls=int((~h[:,0]&y[:,0]).sum()),removed_controls=int((h[:,0]&~y[:,0]).sum()))

def main():
    counts=json.loads((OUT/'complete.json').read_text())
    extra={key:read(key) for key in counts}
    assert all(len(extra[k])==n for k,n in counts.items())
    model=fit(rows('train')+extra['train'])
    val=[summarize(group,model) for group in (rows('val'),extra['val'])]
    choices=[]
    for cut in np.arange(-2.,7.1,.05):
        results=[metrics(q,cut) for q in val]
        if any(x['field']['control']>x['hybrid']['control'] for x in results):continue
        merit=sum(2*x['field']['weak']+x['field']['equal']-3*x['field']['control'] for x in results)
        choices.append((merit,float(cut),results))
    _,cut,stats=max(choices,key=lambda x:(x[0],x[1]))
    config=export(model)
    config.update(threshold=cut,version=1)
    (OUT/'field.json').write_text(json.dumps(config,separators=(',',':'),allow_nan=False))
    report=dict(cut=cut,calibration=stats)
    for key,group in [('test',rows('test')),('generator',extra['generator']),('range400',extra['range400'])]:
        report[key]=metrics(summarize(group,model),cut)
    field={}
    # Local recording scores are optional and excluded from the shared dataset.
    raw=np.load(D/'recorded_scores.npz') if (D/'recorded_scores.npz').exists() else {}
    for name,z in raw.items():
        s=model.decision_function(z[:,4:])[None]
        b=z[:,3]>0
        h=b|(peak(z[None],CFG)[0]>CFG['threshold'])
        y=b|(vote(s,((z[:,1]>0)&(z[:,2]==0))[None])[0]>cut)
        field[name]=[int(b.sum()),int(h.sum()),int(y.sum())]
    report['recordings_reference_hybrid_field']=field
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
if __name__=='__main__':main()
