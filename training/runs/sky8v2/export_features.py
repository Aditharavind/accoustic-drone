"""Export spectral features with allowlisted scene attributes and no recording identifiers."""
from pathlib import Path
import json,hashlib
import numpy as np
ROOT=Path('runs/sky8v2')
out=ROOT/'export'/'repo'/'sky8v2'
def clean(row):
    item={k:row[k] for k in ('seed','kind','temperature_c','rh_pct','snr_db')}
    item['noise']=['esc50' if z.startswith('esc:') else z for z in row['noise']]
    item['rotors']=[{**{k:s[k] for k in ('absorption_path_m','style','family','bpf','seed') if k in s},'recorded':'recording' in s} for s in row['rotors']]
    return item
def main():
    out.mkdir(parents=True,exist_ok=True)
    hashes=[];index={}
    seen=set()
    for folder in ('scenes','hard','motor'):
        for split in ('train','val','test'):
            paths=sorted((ROOT/folder).glob(split+'_*.npz'))
            if not paths:continue
            for i in range(0,len(paths),8):
                batch=paths[i:i+8]
                z=[];info=[]
                for p in batch:
                    with np.load(p,allow_pickle=False) as f:
                        z.append(f['x'])
                        info.extend([clean(m) for m in json.loads(str(f['meta']))])
                a=np.concatenate(z)
                assert a.shape==(len(info),3,6,896) and a.dtype==np.float16 and np.isfinite(a).all()
                for m in info:
                    assert m['seed'] not in seen
                    seen.add(m['seed'])
                dest=out/f'{folder}-{split}-{i//8:03}.npz'
                np.savez(dest,x=a,meta=json.dumps(info,separators=(',',':')))
                with np.load(dest,allow_pickle=False) as verify:
                    assert np.array_equal(verify['x'],a)
                    assert json.loads(str(verify['meta']))==info
                k=str(dest.relative_to(out.parent))
                hashes.append(hashlib.sha256(dest.read_bytes()).hexdigest()+'  '+k+'\n')
                index[k]=dict(split=split,source=folder,groups=len(info),original_start=i)
            print(folder,split,len(paths)*80)
    assert len(seen)==38400
    for name,content in [('manifest.json',json.dumps(index,indent=2)+'\n')]:
        path=out/name
        path.write_text(content)
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  sky8v2/'+name+'\n')
    (out/'SHA256SUMS').write_text(''.join(hashes))
    print('verified',len(index),len(seen))
if __name__=='__main__':main()
