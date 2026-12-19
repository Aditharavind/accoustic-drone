"""Train a CPU binary presence detector with scene-paired negatives and a source validation fold."""
from collections import Counter
import json
import numpy as np
from scipy.special import logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from any_mix import OUT,SPLIT,BANK
from skyear.presence import array_scores
from skyear.hybrid import smooth,digest
from skyear.portable import BinaryForest
from export_presence import export


def load_session(sid):
    with np.load(OUT/'features'/(sid+'.npz')) as f:
        return dict(f)


def score(clf,v):
    p = array_scores(clf,v['x'],v['valid'])
    return logit(np.clip(p,.005,.995))


def train():
    groups = sum(SPLIT.values(),[])
    assert len(set(groups)) == len(groups)
    assert not any(s.startswith(('20261207','20261217','20261114')) for s in SPLIT['train']+SPLIT['calibration'])
    train_x,train_y,w = [],[],[]
    for sid in SPLIT['train']:
        f = load_session(sid)
        x = f['x'][f['valid']]
        train_x.append(x)
        train_y.extend([int('__drone__' in sid)]*len(x))
        w.extend([1/len(x)]*len(x))
    x = np.concatenate(train_x)
    y = np.array(train_y)
    w = np.array(w)
    for k in (0,1):
        w[y==k] /= w[y==k].sum()
    paired,meta = [],[]
    for i in (1000,2000,3000,4000):
        with np.load(OUT/f'pairs_{i}.npz') as f:
            paired.append(f['x'])
            meta.extend(json.loads(str(f['meta'])))
    examples = np.concatenate(paired)
    with np.load(BANK) as f:
        folds = f['folds']
    for r in meta:
        assert r['background'] in SPLIT['train']
        assert all(s in SPLIT['train'] for s in r['sources'] if '__' in s)
    fold = np.array([folds[r['noise_id']] if r['noise_id'] is not None else 0 for r in meta])
    assert max(fold)<=4
    # Hold out entire ESC sources, including both versions of their paired scenes.
    fit = fold<4
    snr = np.array([r['snr_db'] for r in meta])
    wt = np.clip((snr[fit]+32)/16,.1,1)
    wt = np.repeat(3*wt/wt.sum(),2)
    tx = np.vstack([x,examples[fit].reshape(-1,x.shape[1])])
    ty = np.r_[y,np.tile([0,1],int(fit.sum()))]
    val = examples[~fit].reshape(-1,x.shape[1])
    clf = ExtraTreesClassifier(n_estimators=192,min_samples_leaf=6,max_features='sqrt',
                               random_state=971,n_jobs=8)
    clf.fit(tx,ty,sample_weight=np.r_[w,wt])
    clf.n_jobs = 1
    path = OUT/'any.npz'
    export(clf,path)
    test = BinaryForest(path)
    pred = clf.predict_proba(val)
    np.testing.assert_allclose(test.predict_proba(val),pred,atol=1e-10)
    cal = np.concatenate([smooth(score(clf,load_session(s))) for s in SPLIT['calibration']])
    threshold = float(np.nanquantile(cal,.995))
    cfg = dict(forest=str(path),forest_sha256=digest(path),threshold=threshold,alpha=.25,
               calibration=SPLIT['calibration'])
    (OUT/'model.json').write_text(json.dumps(cfg,indent=2))
    stats = dict(real_array_windows=len(x),paired_train=int(fit.sum()),paired_validation=int((~fit).sum()),
                 validation_auc=roc_auc_score(np.tile([0,1],int((~fit).sum())),pred[:,1]),
                 train_count_distribution=dict(Counter(len(r['sources']) for r,m in zip(meta,fit) if m)),
                 train_at_500m=sum(500 in r['distances'] for r,m in zip(meta,fit) if m),
                 train_real=SPLIT['train'],validation_noise_fold=4)
    print(cfg,stats)
    (OUT/'training.json').write_text(json.dumps(stats,indent=2))
    raw = {}
    for s in SPLIT['calibration']+SPLIT['test']+[f'R{i:03d}' for i in range(1,13)]:
        f = load_session(s)
        raw[s] = score(clf,f)
        if len(raw[s]):
            print(s[:35],np.round(np.nanpercentile(smooth(raw[s]),[5,50,95]),2))
    np.savez(OUT/'field_logits.npz',**raw)


if __name__=='__main__':
    train()
