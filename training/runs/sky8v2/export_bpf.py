"""Pack de-identified BPF descriptors and corresponding acoustic scores."""
from pathlib import Path
import hashlib,json
import numpy as np

ROOT=Path('runs/sky8v2/bpf84')
SPLITS={'hybrid':dict(train=1200,val=400,test=480),
        'field400':dict(train=1200,val=320,generator=240,range400=240),
        'confirm':dict(generator=120,range400=120)}

def export(folder):
    folder.mkdir(parents=True,exist_ok=True)
    checks=[]
    for group,sizes in SPLITS.items():
        for split,n in sizes.items():
            z=np.zeros((n,3,11,21))
            x=np.zeros((n,3,11,57),dtype='f')
            meta=[]
            for i in range(n):
                src=ROOT/'paired'/group/f'{split}_{i+(240 if group=="confirm" else 0):04}.npz'
                with np.load(src,allow_pickle=False) as data:
                    record=json.loads(str(data['meta']))
                    assert set(record)<=set('kind start temperature count seed levels rh fixed_source path_m'.split())
                    meta.append(record)
                    steps=11 if record['start'] else 7
                    z[i,:,:steps]=data['z']
                    x[i,:,:steps]=data['x']
            assert np.isfinite(z).all() and np.isfinite(x).all()
            path=folder/f'{group}_{split}.npz'
            np.savez_compressed(path,z=z,x=x,meta=json.dumps(meta))
            checks.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  bpf84/'+path.name+'\n')
            print(path.name,n,path.stat().st_size,flush=True)
    (folder/'SHA256SUMS').write_text(''.join(checks))

if __name__=='__main__':export(ROOT/'export'/'bpf84')
