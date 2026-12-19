"""Fit class probabilities for the current window and the background-referenced window separately."""
from difference import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from pathlib import Path
import hashlib,json,time
import os
from concurrent.futures import ProcessPoolExecutor
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def wait_file(p):
    for _ in range(900):
        if p.exists():return
        time.sleep(1)
    raise RuntimeError('Incomplete block '+str(p))
def read(path):
    with np.load(path) as f:return dict(f)
def features(path):
    v=read(path)
    a=v['fine']
    meta=json.loads(str(v['meta']))
    if path.name.startswith('train'):
        older=np.repeat(a[:,0:1],3,axis=1)
        now=a[:,1:]
    else:
        older=a[:,0,:-LAG]
        now=a[:,0,LAG:]
    z,split=descriptors(older.reshape(-1,16,1024),now.reshape(-1,16,1024))
    return meta,z.reshape(len(a),-1,z.shape[-1]),split
def cache(name,n):
    paths=[ROOT/'cache'/f'{name}_{i:04d}.npz' for i in range(n)]
    with ProcessPoolExecutor(4) as ex:
        pending=[]
        for p in paths:
            wait_file(p)
            pending.append(ex.submit(features,p))
        records=[f.result() for f in pending]
    meta=sum([r[0] for r in records],[])
    assert len(set(z['seed'] for z in meta))==len(meta)
    z=np.concatenate([r[1] for r in records])
    split=records[0][2]
    assert np.isfinite(z).all() and all(r[2]==split for r in records)
    print(name,z.shape,'snapshot features',split,flush=True)
    np.savez(ROOT/(name+'_features.npz'),features=z,split=split,meta=json.dumps(meta))
    return z,meta,split
def peak(scores):
    # Two out of three consecutive observations above threshold.
    return np.maximum(np.minimum(scores[...,:-1],scores[...,1:]).max(-1),
                      np.minimum(scores[...,:-2],scores[...,2:]).max(-1))
def train():
    if not (ROOT/'train_features.npz').exists():x,meta,split=cache('train',400)
    else:
        a=read(ROOT/'train_features.npz')
        x,meta,split=a['features'],json.loads(str(a['meta'])),int(a['split'])
    assert len(x)==2400
    n=2100
    training=x[:n].reshape(-1,x.shape[-1])
    test=x[n:].reshape(-1,x.shape[-1])
    target=np.tile([0,1,1],n)
    wt=np.array([[1.5,np.clip((m['levels'][0]+21)/17,.22,.88),1.] for m in meta[:n]]).ravel()
    log={}
    for name,width in [('snapshot',split),('current',x.shape[-1])]:
        tic=time.monotonic()
        clf=HistGradientBoostingClassifier(learning_rate=.085,max_depth=5,max_leaf_nodes=15,min_samples_leaf=25,
               l2_regularization=1.5,max_iter=130,early_stopping=False,random_state=3210,max_bins=127)
        clf.fit(training[:,:width],target,sample_weight=wt)
        pred=clf.decision_function(test[:,:width]).reshape(-1,3)
        p=ROOT/(name+'.npz')
        save_forest(clf,p)
        restored=Forest(name).score(test).reshape(-1,3)
        np.testing.assert_allclose(pred,restored,atol=2e-6)
        cut=np.sort(pred[:,0])[-4:-2].mean()
        result=dict(sha256=digest(p),weak_auc=roc_auc_score(np.tile([0,1],len(pred)),pred[:,:2].ravel()),
            count=len(pred),added=((pred[:,1:]>cut)&(pred[:,:1]<=cut)).sum(0).tolist(),seconds=round(time.monotonic()-tic,1))
        print(name,result,flush=True)
        log[name]=result
    (ROOT/'training.json').write_text(json.dumps(log,indent=1))
    if not (ROOT/'cal_features.npz').exists():cal,_,_=cache('cal',100)
    else:cal=read(ROOT/'cal_features.npz')['features']
    assert len(cal)==300
    cfg={}
    from any_mix import SPLIT
    for name in ['current','snapshot']:
        net=Forest(name)
        control=peak(net.score(cal.reshape(-1,cal.shape[-1])).reshape(*cal.shape[:2]))
        order=np.sort(control)
        # At most 3 / 300 added noise alerts on this calibration set. No alerts on the
        # previous dated calibration recordings or the first generator segment.
        real=[]
        for key in SPLIT['calibration']+['R001']:
            v=read(Path('runs/weak_1218/cache')/('real_'+key+'.npz'))
            a=v['fine'][:60] if key=='R001' else v['fine']
            assert v['valid'][:len(a)].all()
            real.append(float(peak(net.score(vectors(a[:-LAG],a[LAG:])))))
        threshold=max(float(order[-4:-2].mean()),max(real)+.01)
        cfg[name]=dict(cut=threshold,sha256=log[name]['sha256'],controls=int((control>threshold).sum()),calibration_max=real)
        print(name,cfg[name],flush=True)
    (ROOT/'config.json').write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':train()
