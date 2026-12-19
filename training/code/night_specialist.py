"""Train a separate classifier on paired backgrounds and predominantly distant sources."""
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from export_presence import export
from skyear.portable import BinaryForest
from skyear.hybrid import digest
from night_mix import ROOT,VAL_BLOCKS,NEW
from any_mix import SPLIT,OUT,BANK

dest=ROOT/'specialist'
dest.mkdir(exist_ok=True)
data=[]
rows=[]
with np.load(BANK) as f:
    folds=f['folds']
for base,n in [(ROOT,44),(Path('runs/physics'),144)]:
    for i in range(VAL_BLOCKS,n):
        with np.load(base/'blocks'/f'{i:03d}.npz') as f:
            info=json.loads(str(f['meta']))
            assert all(r['noise'] is None or folds[r['noise']]<=3 for r in info)
            assert all(r['background'] in SPLIT['train'] for r in info)
            data.append(f['x'])
            rows.extend(info)
x=np.concatenate(data)
levels=np.array([r['snr'] for r in rows])
rel=np.clip((levels+29)/15,.03,1.)
# Matched control carries the same total weight as its two positive counterparts.
w=np.column_stack([rel[:,0],rel[:,1]*.25])
w=np.column_stack([w.sum(1),w])
w=w/w.sum()*2
xs=[x.reshape(-1,126)]
ys=[np.tile([0,1,1],len(x))]
ws=[w.ravel()]
for sid in SPLIT['train']+NEW:
    with np.load(OUT/'features'/(sid+'.npz')) as f:
        v=f['x'][f['valid']]
    k=int(sid in NEW or '__drone__' in sid)
    xs.append(v)
    ys.append(np.full(len(v),k))
    ws.append(np.full(len(v),.02/len(v)))
model=ExtraTreesClassifier(n_estimators=112,n_jobs=7,min_samples_leaf=12,max_depth=24,max_features=16,random_state=77021)
print('fitting',len(rows),flush=True)
model.fit(np.vstack(xs),np.concatenate(ys),sample_weight=np.concatenate(ws))
path=dest/'weak.npz'
export(model,path)
portable=BinaryForest(path)
test=[]
for j in range(VAL_BLOCKS):
    with np.load(ROOT/'blocks'/f'{j:03d}.npz') as f:
        test.append(f['x'])
test=np.concatenate(test).reshape(-1,126)
probs=model.predict_proba(test)
np.testing.assert_allclose(portable.predict_proba(test),probs,atol=1e-10)
q=probs[:,1].reshape(-1,3)
cfg=json.loads(Path('runs/physics/config.json').read_text())
cfg.update(specialist=str(path),specialist_sha256=digest(path),
           low=float(np.quantile(q[:,0],.60)),high=float(np.quantile(q[:,0],.97)))
stats=dict(training_groups=len(x),triplet_500=sum(r['far']==500 for r in rows),validation_auc=roc_auc_score(np.tile([0,1,1],len(q)),q.ravel()),
           far_new=int(((q[:,1]>cfg['high'])&(q[:,0]<=cfg['high'])).sum()),control_quantiles=np.quantile(q[:,0],[.10,.5,.6,.9,.97,.99]).tolist())
print(stats,flush=True)
(dest/'training.json').write_text(json.dumps(stats,indent=2))
(dest/'config.json').write_text(json.dumps(cfg,indent=2))
