"""Score generated scenes once, preserving the matching controls for every condition."""
import json
from pathlib import Path
import numpy as np
from scipy.special import logit
from skyear.portable import BinaryForest

OUT = Path('runs/any_drone')


def collect(kind,clf):
    docs,values = [],[]
    for p in sorted((OUT/'scenes').glob(kind+'_*.npz')):
        with np.load(p) as f:
            rows=json.loads(str(f['meta']))
            docs.extend(rows)
            values.extend((x,valid,gaps,penalty) for x,valid,gaps,penalty in zip(f['x'],f['valid'],f['gaps'],f['penalty']))
    assert len(docs)==(472 if kind=='stress' else 1200)
    x,valid,gaps,penalty=map(np.stack,zip(*values))
    flat=x[valid]
    s=np.zeros(valid.shape)
    s[valid]=np.concatenate([clf.predict_proba(flat[i:i+512])[:,1] for i in range(0,len(flat),512)])
    raw=np.divide(s.sum(2),valid.sum(2),out=np.full(s.shape[:2],np.nan),where=valid.any(2))
    raw=logit(raw.clip(.005,.995))
    np.savez(OUT/f'{kind}_scores.npz',raw=raw,meta=json.dumps(docs),valid=valid,gaps=gaps,penalty=penalty)
    if kind=='stress':
        for label in (10,0,-10,'noise'):
            pick=[i for i,d in enumerate(docs) if ('noise' if d['id']>=1000 else d['db'])==label]
            print(label,len(pick),np.nanpercentile(np.nanmedian(raw[pick],1),[5,25,50,75,90,95,99]).round(2))


if __name__=='__main__':
    import sys
    clf=BinaryForest(OUT/'any.npz')
    for kind in sys.argv[1:] or ['stress','range']:
        collect(kind,clf)
