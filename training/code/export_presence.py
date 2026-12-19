"""Build a compact replay bundle from the trusted local day7 training run."""
import json
from pathlib import Path
import pickle
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from skyear.hybrid import digest
from skyear.portable import BinaryForest


def export(clf, dest):
    assert clf.classes_.tolist()==[0,1]
    values = []
    roots = []
    offset = 0
    for estimator in clf.estimators_:
        t = estimator.tree_
        roots.append(offset)
        # Leaves point to themselves so that established decisions stay fixed.
        def child(edges):
            return (np.where(edges < 0, np.arange(t.node_count), edges) + offset).astype('i4')
        p = t.value[:, 0]
        values.append((child(t.children_left), child(t.children_right), t.threshold,
                       np.maximum(t.feature, 0).astype('i4'), p[:,1]/p.sum(1).clip(min=1e-12)))
        offset += t.node_count
    keys = ('left','right','threshold','feature','probability')
    np.savez_compressed(dest, roots=np.asarray(roots), depth=max(e.tree_.max_depth for e in clf.estimators_),
                        n_features=clf.n_features_in_, **{k:np.concatenate(a) for k,a in zip(keys,zip(*values))})


if __name__ == '__main__':
    out = Path('runs/supervisor')
    with (out/'diverse_day7.pkl').open('rb') as stream:
        clf = pickle.load(stream)['classifier']
    dst = out/'diverse_day7.npz'
    export(clf, dst)
    forest = BinaryForest(dst)
    n = 0
    for p in (out/'features').glob('*.npz'):
        with np.load(p) as f:
            x = f['feat'][f['valid']]
        if not len(x):
            continue
        np.testing.assert_allclose(forest.predict_proba(x), clf.predict_proba(x), atol=1e-10)
        n += len(x)
    print('Matched sklearn predictions across',n,'array windows')
    with ZipFile(out/'SkyEar-presence.zip.part','w', compression=ZIP_DEFLATED) as z:
        for config_name in ['hybrid_day7.json','hybrid_site.json']:
            cfg = json.loads((out/config_name).read_text())
            cfg.update(forest=str(dst), forest_sha256=digest(dst))
            z.writestr(str(out/config_name), json.dumps(cfg,indent=2))
        z.write(dst)
        z.write(cfg['cnn'])
        z.write('code/detect_presence.py')
        for name in ['__init__','features','gpu_health','hybrid','model','pkt','portable','presence']:
            z.write('code/skyear/'+name+'.py')
        z.writestr('requirements.txt','numpy>=1.24\nscipy>=1.10\ntorch>=2.6\n')
        z.write('reports/PRESENCE_README.md','README.md')
    (out/'SkyEar-presence.zip.part').replace(out/'SkyEar-presence.zip')
