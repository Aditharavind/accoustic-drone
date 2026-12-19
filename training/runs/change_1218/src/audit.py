"""Count unique generated groups. Compare alarms at event level, not overlapping frames."""
import json,hashlib
import numpy as np
from difference import ROOT
from pathlib import Path
def read(key):return json.loads((ROOT/(key+'.json')).read_text())
def check():
    ids=set()
    parts={}
    for split,n in [('train',2400),('cal',300),('road',288)]:
        meta=[]; unique=set()
        for p in sorted((ROOT/'cache').glob(split+'_*.npz')):
            with np.load(p) as f:
                meta.extend(json.loads(str(f['meta'])))
                for a in f['fine']:
                    unique.add(hashlib.sha256(a.tobytes()).hexdigest())
        group=set(m['seed'] for m in meta)
        assert len(unique)==len(group)==len(meta)==n and ids.isdisjoint(group)
        ids.update(group)
        parts[split]=dict(n=n,min=min(group),max=max(group))
        if split=='train':
            parts['train'].update(fit_real_source_groups=sum(m['real'] for m in meta[:2100]),fit_multiple=sum(m['count']>1 for m in meta[:2100]),fit_noise_entry=sum(m['arrival'] for m in meta[:2100]))
    return parts
def paired(split):
    a=read(split+'_detail')
    def hits(k):return np.array([[z[k]['control']]+[x is not None for x in z[k]['delay']] for z in a],int)
    by=np.array([z['event'] for z in a])
    out={}
    for comp in ['previous','snapshot']:
        delta=hits('current')-hits(comp)
        assert len(np.unique(by))==24
        blocks=np.stack([delta[by==i].mean(0) for i in range(24)])
        rng=np.random.default_rng(5412)
        reps=rng.integers(0,24,size=(10000,24))
        ci=np.quantile(100*blocks[reps].mean(1),[.025,.975],axis=0).round(2)
        out[comp]=dict(gain=(delta>0).sum(0).tolist(),loss=(delta<0).sum(0).tolist(),interval=ci.tolist())
    return out
if __name__=='__main__':
    results=dict(splits=check(),entry=paired('entry'),road=paired('road'))
    print(results)
    (ROOT/'audit.json').write_text(json.dumps(results,indent=2))
