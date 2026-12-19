"""Pack matched chronological feature tables. No original audio or filenames."""
from train_hybrid import rows,D
import hashlib,json
import numpy as np
out=D.parent/'packed'/'repo'/'hybrid'
def export(folder):
    folder.mkdir(parents=True,exist_ok=True)
    checks=[]
    for key in ('train','val','test'):
        pairs=rows(key)
        z=np.zeros((len(pairs),3,11,21),dtype=np.float64)
        for i,(observations,m) in enumerate(pairs):
            z[i,:,:observations.shape[1]]=observations
        data=[m for _,m in pairs]
        assert all(set(m)=={'kind','start','temperature','count','seed','levels'} for m in data)
        f=folder/(key+'.npz')
        np.savez_compressed(f,z=z,meta=json.dumps(data,separators=(',',':')))
        with np.load(f,allow_pickle=False) as audit:
            assert np.array_equal(audit['z'],z)
        checks.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  hybrid/'+f.name+'\n')
        print(f.name,f.stat().st_size)
    (folder/'SHA256SUMS').write_text(''.join(checks))
if __name__=='__main__':export(out)
