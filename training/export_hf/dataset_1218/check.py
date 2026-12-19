"""Re-read the exported features and test their links to the original training inputs."""
from pathlib import Path
import numpy as np,json,hashlib
import pyarrow.parquet as pq
root=Path(__file__).parent/'repo'
orig=Path('runs/million_1218')
spec=Path('runs/reject_1218/cache')
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check():
    summary={}
    for group in ('million','spectral'):
        lines=(root/group/'SHA256SUMS').read_text().splitlines()
        for line in lines:
            digest,name=line.split()
            assert sha(root/name)==digest,name
        print(group,len(lines),'checksums OK')
    for line in (orig/'ready.sha256').read_text().splitlines():
        digest,name=line.split()
        assert sha(root/'million'/name)==digest
    for split in ['train','validation','test']:
        idx=pq.read_table(root/'million'/(split+'.parquet'))
        n=len(idx)
        v=idx.column('variant').to_numpy()
        assert np.array_equal(v,np.arange(n)%3)
        assert np.array_equal(idx.column('drone_present').to_numpy(),v!=0)
        assert idx.column('distance_m').null_count==n//3
        assert idx.column('snr_db').null_count==n//3
        for path in idx.column('file').unique().to_pylist():
            import pyarrow.compute as pc
            chunk=idx.filter(pc.equal(idx.column('file'),path))
            with np.load(root/path) as a:
                x=a['x'];m=a['meta']
                assert len(x)*3==len(chunk)
                assert np.array_equal(chunk.column('group_in_file').to_numpy(),np.repeat(np.arange(len(x)),3))
                for j in (1,2):
                    assert np.array_equal(chunk.column('distance_m').to_numpy()[j::3],m[:,4-j])
                    assert np.array_equal(chunk.column('snr_db').to_numpy()[j::3],m[:,j-1])
        summary[split]=n
        print(split,n,'index and original features match')
    src=json.loads((root/'spectral/manifest.json').read_text())
    seeds=set();groups={}
    for part in src['files']:
        path=part['file']
        with np.load(root/path,allow_pickle=False) as a:
            m=json.loads(str(a['meta']))
            assert a['fine'].shape==tuple(part['shape']) and len(m)==part['groups']
            assert len(a['scene_presence'])==a['fine'].shape[1]
        for item in m:
            assert not {'sid','sid2','source','site'}&set(item)
            assert item['seed'] not in seeds
            seeds.add(item['seed'])
        key=(path.split('/')[1],part['split'])
        groups[key]=groups.get(key,0)+len(m)
    assert len(seeds)==7992 and groups[('sequence','train')]==3240 and groups[('sequence','validation')]==360
    print('groups',len(seeds),'fields screened')
    files=sorted(p for p in root.rglob('*') if p.is_file())
    assert not [p for p in files if p.suffix not in ('.npz','.md','.py','.parquet','.json','')]
    print('total',len(files),sum(p.stat().st_size for p in files))
if __name__=='__main__':check()
