"""Fit a BPF-only verifier and calibrate its contribution on matched sequences."""
import json,sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from train_field import CFG,vote
from train_hybrid import D,peak,measure,support
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'app'))
from rotor_vote import Rule,RotorModel
OUT=D.parent/'bpf84'

def records(folder,split,n):
    files=sorted((OUT/'paired'/folder).glob(split+'_*.npz'))
    if len(files)!=n:raise ValueError((folder,split,len(files),n))
    result=[]
    for path in files:
        with np.load(path,allow_pickle=False) as data:
            z,x,m=data['z'],data['x'],json.loads(str(data['meta']))
        if z.shape[:2]!=x.shape[:2] or x.shape[-1]!=57 or not np.isfinite(x).all():
            raise ValueError(path)
        result.append((z,x,m))
    assert len({m['seed'] for z,x,m in result})==n
    return result

def fit(groups):
    features=[];labels=[];weights=[]
    for z,x,m in groups:
        ok=(z[0,:,0]>=m['start']+2)&(z[:,:,1]>0).all(0)
        if not ok.any():continue
        features.append(x[:,ok].reshape(-1,x.shape[-1]))
        labels.extend(np.repeat([0,1,1],ok.sum()))
        weak=.15 if m.get('fixed_source') and m['path_m']>=300 else .65
        weights.extend(np.repeat([2,weak,1],ok.sum())*6/ok.sum())
    model=HistGradientBoostingClassifier(max_iter=110,max_depth=4,max_leaf_nodes=12,min_samples_leaf=80,
            l2_regularization=8,learning_rate=.08,early_stopping=False,random_state=84)
    model.fit(np.concatenate(features),labels,sample_weight=weights)
    return model

def export(model):
    forests=[]
    for tree, in model._predictors:
        rows=[]
        for s in tree.nodes:
            leaf=bool(s['is_leaf'])
            rows.append([int(s['feature_idx']),float(s['num_threshold']),
                         -1 if leaf else int(s['left']),-1 if leaf else int(s['right']),float(s['value'])])
        forests.append(rows)
    return dict(trees=forests,bias=float(model._baseline_prediction[0,0]),version=1,inputs=57)

def scores(rows,model):
    combined=np.concatenate([x.reshape(-1,57) for z,x,m in rows])
    values=model.decision_function(combined)
    output=[];idx=0
    for z,x,m in rows:
        n=x.shape[0]*x.shape[1]
        s=values[idx:idx+n].reshape(z.shape[:2]);idx+=n
        ok=(z[...,1]>0)&(z[...,2]==0)
        hy=(z[...,3]>0)|(peak(z,CFG)>CFG['threshold'])
        linear=np.round(support(CFG,z[...,4:]),5)
        after=z[...,0]>m['start'];after[0]=True
        output.append((z[...,0],ok,hy,linear,s,after))
    return output

def summarize(data,w):
    rows=[]
    for t,ok,h,linear,s,after in data:
        p=np.pad(np.where(ok,s,np.inf),((0,0),(2,0)),constant_values=np.inf)
        gate=np.maximum(np.maximum(p[:,:-2],p[:,1:-1]),p[:,2:])
        b=(h&after).any(1)
        veto=np.where(h&after,gate,-np.inf).max(1)
        addition=np.where(after,vote(linear+w*s,ok),-np.inf).max(1)
        rows.append((b,veto,addition))
    return [np.stack(k) for k in zip(*rows)]

def metrics(pack,floor,threshold):
    h,g,a=pack
    y=(g>floor)|(a>threshold)
    return dict(hybrid=measure(h),bpf=measure(y),added_controls=int((~h[:,0]&y[:,0]).sum()),
                removed_controls=int((h[:,0]&~y[:,0]).sum()),
                lost_hits=((h[:,1:]&~h[:,:1])&~(y[:,1:]&~y[:,:1])).sum(0).tolist())

def select(groups):
    # Include the exact Hybrid fallback. Do not inflate the number of control
    # alerts on any calibration split. Bound losses on each signal level.
    best=None
    for w in (0.,.25,.5,.75,1.,1.5,2.):
        packs=[summarize(g,w) for g in groups]
        for floor in (-100.,-3.,-2.5,-2.,-1.5,-1.,-.5,0.):
            for threshold in np.r_[CFG['threshold'],np.arange(2.15,8.,.1)]:
                comparisons=[metrics(p,floor,threshold) for p in packs]
                if any(c['bpf']['control']>c['hybrid']['control'] or
                       any(lost>c['hybrid'][k]*.08 for k,lost in zip(('weak','equal'),c['lost_hits']))
                       for c in comparisons):continue
                gain=sum(2*c['bpf']['weak']+c['bpf']['equal']-3*c['bpf']['control']
                         -2*sum(c['lost_hits'])-c['added_controls'] for c in comparisons)
                key=(gain,-floor,-w,threshold)
                if best is None or key>best[0]:
                    best=(key,dict(weight=w,floor=floor,threshold=float(threshold)),comparisons)
    return best[1:]

def replay(cfg,t,ok,h,linear,s):
    rule=Rule(cfg)
    return np.array([rule.step(*r)[0] for r in zip(t,h,linear,s,ok)])

def main():
    train=records('hybrid','train',1200)+records('field400','train',1200)
    learner=fit(train)
    print('Fit',len(train),flush=True)
    val=[scores(records(*job),learner) for job in (('hybrid','val',400),('field400','val',320),
                                                   ('field400','generator',240))]
    cfg,results=select(val)
    print('calibration',cfg,results,flush=True)
    report=dict(settings=cfg,validation=results)
    packed=dict(**export(learner),**cfg)
    runtime=RotorModel(packed)
    windows=0
    for tag,job in (('mixed',('hybrid','test',480)),('distance',('field400','range400',240)),
                    ('generator',('confirm','generator',120)),('range400',('confirm','range400',120))):
        rows=records(*job)
        test=scores(rows,learner)
        reports=metrics(summarize(test,cfg['weight']),cfg['floor'],cfg['threshold'])
        live=[]
        for (_,x,_),(t,ok,h,linear,s,after) in zip(rows,test):
            exported=np.array([runtime.score(r) for r in x.reshape(-1,57)]).reshape(s.shape)
            assert np.max(np.abs(s-exported))<1e-6
            windows+=s.size
            stream=np.stack([replay(cfg,*q) for q in zip(t,ok,h,linear,exported)])
            live.append((stream&after).any(1))
        assert reports['bpf']==measure(np.stack(live))
        report[tag]=reports
        print(tag,reports,flush=True)
    report['verified_windows']=windows
    if (OUT/'replays.npz').exists() and (D/'recorded_scores.npz').exists():
        archive={}
        with np.load(OUT/'replays.npz') as tracks,np.load(D/'recorded_scores.npz') as raw:
            for name in raw:
                row=scores([(raw[name][None],tracks[name][None],{'start':0})],learner)[0]
                t,ok,h,linear,s=(x[0] for x in row[:5])
                actual=replay(cfg,t,ok,h,linear,s)
                first=lambda y:float(t[y][0]) if y.any() else None
                archive[name]=[first(h),first(actual),int(h.sum()),int(actual.sum())]
        report['recordings']=archive
        print('archive',list(archive.values()))
    (OUT/'bpf.json').write_text(json.dumps(packed,separators=(',',':'),allow_nan=False))
    (OUT/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':main()
