"""Pack matched chronological feature tables. No original audio or filenames."""
from train_hybrid import rows,D
import hashlib,json
import numpy as np
out=D.parent/'packed'/'repo'/'hybrid'
def export(folder,field=False):
    folder.mkdir(parents=True,exist_ok=True)
    checks=[]
    if field:
        from train_field import read,OUT
        splits=dict(train=1200,val=320,generator=240,range400=240)
        if (OUT/'confirm').exists():
            splits.update(confirm_generator=120,confirm_range400=120)
        keys={'seed','start','temperature','rh','path_m','levels','fixed_source'}
    else:
        splits=dict(train=1200,val=400,test=480)
        keys={'kind','start','temperature','count','seed','levels'}
    for key,n in splits.items():
        if key.startswith('confirm_'):
            pairs=[]
            for path in sorted((OUT/'confirm').glob(key.removeprefix('confirm_')+'_*.npz')):
                with np.load(path,allow_pickle=False) as f:
                    pairs.append((f['z'],json.loads(str(f['meta']))))
        else:
            pairs=read(key) if field else rows(key)
        assert len(pairs)==n
        z=np.zeros((len(pairs),3,11,21),dtype=np.float64)
        for i,(observations,m) in enumerate(pairs):
            z[i,:,:observations.shape[1]]=observations
        data=[m for _,m in pairs]
        assert all(set(m)==keys for m in data)
        f=folder/(key+'.npz')
        np.savez_compressed(f,z=z,meta=json.dumps(data,separators=(',',':')))
        with np.load(f,allow_pickle=False) as audit:
            assert np.array_equal(audit['z'],z)
        checks.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+folder.name+'/'+f.name+'\n')
        print(f.name,f.stat().st_size)
    (folder/'SHA256SUMS').write_text(''.join(checks))
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--field',action='store_true')
    args=cli.parse_args()
    export(out.with_name('field400') if args.field else out,args.field)
