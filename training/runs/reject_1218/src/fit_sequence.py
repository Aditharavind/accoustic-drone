from sequence_net import *
from difference import save_forest
from fine import D
from any_mix import SPLIT
from night_mix import NEW
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import json,time,torch
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.set_flush_denormal(True)
def recorded(net):
    x=[];y=[];wt=[]
    for sid in SPLIT['train']+NEW+['check_2']:
        with np.load(D/'cache'/('real_'+sid+'.npz')) as f:
            ok=f['valid'].all(1)
            if sid=='check_2':ok[27:]=False
            idx=np.flatnonzero(ok[2:]&ok[1:-1]&ok[:-2])[::2]
            if not len(idx):continue
            v=f['fine'][idx[:,None]+np.arange(3)[None,:]]
        x.append(net.features(v))
        y.extend([int(sid in NEW or '__drone__' in sid)]*len(v))
        wt.extend([50/len(v)]*len(v))
    return np.concatenate(x),np.array(y),np.array(wt)
def fit():
    net=Verifier(train=True)
    xs=[];m=[]
    for i in range(0,600,10):
        block=[]
        for j in range(i,i+10):
            p=DEST/'cache'/f'sequence_{j:04}.npz'
            for _ in range(600):
                if p.exists():break
                time.sleep(1)
            with np.load(p) as f:
                m.extend(json.loads(str(f['meta'])))
                block.append(f['fine'].reshape(-1,3,16,1024))
        xs.append(net.features(np.concatenate(block)))
        if i%100==0:print('features',i)
    assert len(set(v['seed'] for v in m))==3600
    data=np.concatenate(xs);n=3240
    test=data[2*n:]
    x,y,wt=recorded(net)
    w=np.array([[1.15,np.clip((v['snr']+19)/15,.4,1.)] for v in m[:n]]).ravel()
    clf=HistGradientBoostingClassifier(learning_rate=.060,max_depth=5,max_leaf_nodes=14,min_samples_leaf=25,
        l2_regularization=2.,max_iter=140,early_stopping=False,random_state=5610,max_bins=127)
    clf.fit(np.concatenate([data[:2*n],x]),np.r_[np.tile([0,1],n),y],sample_weight=np.r_[w,wt])
    p=DEST/'verifier.npz'
    save_forest(clf,p)
    with np.load(p) as f:net.tree=dict(f)
    score=net.score(test)
    np.testing.assert_allclose(clf.decision_function(test),score,atol=2e-6)
    auc=float(roc_auc_score(np.tile([0,1],len(score)//2),score))
    meta=dict(sha256=digest(p),n=n,real_windows=len(y),real_source=sum(v['real'] for v in m[:n]),multiple=sum(v['count']>1 for v in m[:n]),validation=len(score)//2,auc=auc,features=x.shape[-1])
    (DEST/'verifier.json').write_text(json.dumps(meta,indent=2))
    print(meta)
if __name__=='__main__':fit()
