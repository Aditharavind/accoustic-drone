"""Frozen recording checks. No recording here is used to fit or threshold the whine model."""
from pathlib import Path
import json,sys
import numpy as np
from whine_features import features,N
R=Path('runs/sky8v2')
def export():
    sessions={}
    def add(name,files):
        x=[np.load(k,mmap_mode='r',allow_pickle=False) for k in files]
        samples=min(map(len,x))
        waves=np.stack([q[:samples,1] for q in x]).astype('f')
        assert np.isfinite(waves).all()
        blocks=[features(waves[:,i:i+N]) for i in range(0,samples-N+1,8000)]
        sessions[name]=np.stack(blocks)
        print(name,len(blocks))
    for f in sorted(Path('features/cache').glob('20261207_line__*')):
        add(f.name,[f/(k+'.npy') for k in ('A8','B2','C9')])
    for sid in ['R001','R004','R008','R009','R010','R012']:
        add(sid,[f'runs/clean_presence/cache/{sid}_{j}.npy' for j in range(3)])
    np.savez(R/'recorded.npz',**sessions)
def evaluate():
    from robust_net import WhineMonitor
    import torch
    torch.set_num_threads(3)
    monitor=WhineMonitor(R/'candidate_c')
    sessions=[]
    with torch.inference_mode(), np.load(R/'recorded.npz') as f:
        for key in f.files:
            score=torch.cat([monitor.model(x).sigmoid() for x in torch.from_numpy(f[key]).split(128)]).numpy()
            if key=='R001':
                # First 30s used in new training. Restart persistence at 33s with 3s buffer.
                score=score[66:]
                key='R001b'
            valid=(score>monitor.threshold)
            hit=np.convolve(valid.astype('i'),np.ones(3,dtype='i'))[:len(score)]==3
            first=np.where(hit)[0]
            row=dict(name=key,scene='background' if 'background' in key or key=='R001b' else 'drone',
                     windows=len(hit),above=int(valid.sum()),persistent=int(hit.sum()),
                     first_s=2+float(first[0])*.5 if first.size else None,
                     max_score=float(score.max()),mean_score=float(score.mean()))
            print(key,len(hit),row['above'],row['persistent'],row['first_s'],round(row['max_score'],3))
            sessions.append(row)
    (R/'candidate_c/recorded.json').write_text(json.dumps(sessions,indent=2))
if __name__=='__main__':
    if 'export' in sys.argv: export()
    else:evaluate()
