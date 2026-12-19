from integrate import *
from pathlib import Path
from any_mix import SPLIT
from fusion import series
import json,torch
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.set_flush_denormal(True)
K=Path('runs/kalman_1218')
def read_data(file):
    with np.load(file) as f:return dict(f)
def unpack(p):
    a=read_data(p)
    if not 'x' in a:
        old=read_data(K/'cache'/p.name)
        if 'meta' in a:assert json.loads(str(a['meta']))==json.loads(str(old['meta'])),p.name
        assert np.array_equal(old['valid'],a['valid'])
        a.update(old)
    return a
def scenes(key,eng):
    import time
    needed={'tune':96,'challenge':144,'test':72,'esc':100,'range':96}[key]
    for _ in range(300):
        if len(list((D/'cache').glob(key+'_*.npz')))==needed:break
        time.sleep(2)
    if (D/(key+'_pred.npz')).exists() and __import__('os').environ.get('FROZEN_PRED')=='1':
        v=read_data(D/(key+'_pred.npz'))
        meta=json.loads(str(v.pop('meta')))
        return meta,v
    paths=sorted((D/'cache').glob(key+'_*.npz'))
    allrows=[];meta=[]
    for i in range(0,len(paths),12):
        groups=[unpack(p) for p in paths[i:i+12]]
        for a in groups:meta.extend(json.loads(str(a.pop('meta'))))
        allrows.append(eng.predict({k:np.concatenate([a[k] for a in groups]) for k in groups[0]}))
    assert len(set(a['seed'] for a in meta))=={'test':144,'tune':384,'challenge':288,'range':192,'esc':400}[key]
    v={k:np.concatenate([z[k] for z in allrows]) for k in allrows[0]}
    assert v['valid'].all()
    np.savez(D/(key+'_pred.npz'),meta=json.dumps(meta),**v)
    return meta,v
def real(k,eng):
    name='R001' if k.startswith('R001') else k.split('@')[0]
    a=unpack(D/'cache'/('real_'+name+'.npz'))
    sl={'check_2@val':slice(32,39),'check_2@test':slice(44,None),'R001a':slice(60),'R001b':slice(66,None)}.get(k,slice(None))
    return eng.predict({x:y[sl] for x,y in a.items()})
def old_rows(v,cfg):
    return list(series(v['pred'][:,0],v['r'],v['valid'],v['gaps'],v['penalty'],cfg['old_threshold']))
def maxima(y,r,penalty):
    # Fast vectorized replica for individual all-healthy seven-update sequences.
    assert y.shape==r.shape==penalty.shape and y.shape[-1]==7
    obs=y-np.stack([np.median(penalty[...,:j+1],axis=-1) for j in range(7)],axis=-1)
    tmp=[obs[...,0]]
    var=r[...,0]
    for j in range(1,7):
        var=var+.18
        gain=var/(var+r[...,j])
        tmp.append(tmp[-1]+gain*(obs[...,j]-tmp[-1]))
        var=var*(1.-gain)
    a=np.stack(tmp,-1)
    fast=np.stack([np.sort(a[...,i:i+5],axis=-1)[...,-3] for i in range(3)],-1).max(-1)
    slow=np.sort(obs,axis=-1)[...,1:6].mean(-1)
    return fast,slow
def alerts(v,cfg):
    if cfg.get('old'):
        fast,_=maxima(v['pred'][...,0],v['r'],v['penalty'])
        return fast>cfg['old_threshold']
    fast,slow=maxima(mix(v['pred'],cfg),v['r'],v['penalty']*cfg['penalty_weight'])
    result=(fast>cfg['threshold'])|((slow>cfg['long_threshold']) & cfg['long'])
    if cfg.get('preserve'):
        result |= alerts(v,dict(cfg,old=True))
    return result
def counts(z):
    return [int(z[:,0].sum())]+[int((a&~z[:,0]).sum()) for a in z[:,1:].T]
def subset(v,i,j):return {k:a[i,j] for k,a in v.items()}
def fit(eng):
    meta,v=scenes('tune',eng)
    controls=v['pred'][:,0].reshape(-1,3)
    mean=np.median(controls,axis=0)
    scale=np.maximum(.4,(np.quantile(controls,.90,axis=0)-np.quantile(controls,.10,axis=0))/2.56)
    val=[real(k,eng) for k in SPLIT['calibration']+['R001a','check_2@val']]
    common=dict(old_threshold=eng.old.config['threshold'],alpha=1.,mean=mean.tolist(),scale=scale.tolist())
    profiles={'old':dict(common,old=True)}
    params=[]
    for w in [[1,0,0],[0,1,0],[0,0,1],[0,.5,.5],[.25,.375,.375],[.5,.25,.25],[.75,.125,.125],[.25,.6,.15],[.25,.15,.6]]:
        # Require independent generator rejection at calibration. The prior penalty
        # measures machinery tones with weak broadband support. It never hard-vetoes.
        cfg=dict(common,weights=w,penalty_weight=1.25)
        fast,slow=maxima(mix(v['pred'],cfg),v['r'],v['penalty']*cfg['penalty_weight'])
        for delta in [None,.20,.45]:
            go=fast if delta is None else np.maximum(fast,slow+delta)
            # Same control budget as the sensitive Kalman run.
            cut=float(np.sort(go[:,0])[-17:-15].mean())
            item=dict(cfg,threshold=cut,long=delta is not None,long_threshold=cut-(delta or 0.))
            flags=alerts(v,item)
            assert np.array_equal(flags,go>cut)
            ctrl,add=counts(flags)
            nuisance=[sum(r['alarm'] for r in replay_scores(q,item)) for q in val]
            # Favor stable real negatives. No test or public recordings enter selection.
            score=add-10*sum(x>0 for x in nuisance)-sum(nuisance)-500*int(nuisance[2]>0)
            params.append(dict(item,validation=[ctrl,add],active=nuisance,score=score))
    profiles['selected']=max(params,key=lambda c:c['score'])
    best=profiles['selected']
    profiles['short']=next(c for c in params if not c['long'] and c['weights']==best['weights'])
    profiles['persistent']=max([c for c in params if c['long'] and c['weights']==best['weights']],key=lambda c:c['score'])
    for k,w in [('spectral',[0,1,0]),('harmonic',[0,0,1])]:
        profiles[k]=max([c for c in params if c['weights']==w],key=lambda c:c['score'])
    profiles['guarded']=best
    for name in ['selected','short','persistent']:
        c=dict(profiles[name],preserve=True)
        c['validation']=counts(alerts(v,c))
        c['active']=[sum(r['alarm'] for r in replay_scores(q,c)) for q in val]
        profiles[name]=c
    best=profiles['selected']
    print('Calibration',counts(alerts(v,profiles['old'])),best)
    for i in range(0,len(meta),17):
        for j in range(2):
            for cfg in [best,profiles['short'],profiles['persistent']]:
                a=replay_scores(subset(v,i,j),cfg)
                assert any(x['alarm'] for x in a)==bool(alerts(v,cfg)[i,j])
    (D/'grid.json').write_text(json.dumps(params,indent=1))
    archive=dict(profiles,sha256={k:digest(D/(k+'.pt')) for k in KINDS})
    (D/'config.json').write_text(json.dumps(archive,indent=2))
    return profiles
def eval_synthetic(eng,profs,split):
    meta,v=scenes(split,eng)
    kinds=np.array([m['kind'] for m in meta])
    flags={k:alerts(v,c) for k,c in profs.items()}
    if split in ['challenge','test']:
        ref=read(K/(split+'_events.json'))['alerts']['sensitive_kalman']
        assert np.array_equal(ref,flags['old'])
    out={}
    for name,z in flags.items():
        groups={'all':counts(z)}
        for key in sorted(set(kinds)):
            groups[key]=counts(z[kinds==key])
        if split=='range':
            groups['traffic']=counts(z[kinds!='ambient'])
        if split=='challenge':
            for n in [1,2]:groups[str(n)+'source']=counts(z[np.array([a['count']==n for a in meta])])
        out[name]=groups
        print(split,name,groups['all'])
    (D/(split+'_results.json')).write_text(json.dumps(out,indent=1))
    (D/(split+'_alerts.json')).write_text(json.dumps({k:z.tolist() for k,z in flags.items()}))
def eval_real(eng,profs):
    out={}
    for k in SPLIT['test']+['R001b','R004','R008','R009','R010','R012','check_2@test']:
        row=real(k,eng)
        q={}
        for name,c in profs.items():
            pred=old_rows(row,c) if name=='old' else replay_scores(row,c)
            q[name]=dict(active=sum(int(a['alarm']) for a in pred),windows=len(pred),blind=sum(a['state']=='BLIND' for a in pred),starts=[a['t_s'] for a in pred if a['alarm_onset']])
        out[k]=q
        print(k,q['old']['active'],q['selected']['active'],len(pred))
    (D/'recordings.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':
    eng=Engines()
    profs=fit(eng)
    eval_real(eng,profs)
    for split in ['challenge','test','range','esc']:eval_synthetic(eng,profs,split)
