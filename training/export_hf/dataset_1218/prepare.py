"""Make a private feature dataset with anonymous source identifiers and reproducible splits."""
from pathlib import Path
import numpy as np, hashlib, json,os,shutil
import pyarrow as pa, pyarrow.parquet as pq
from any_mix import SPLIT
from night_mix import NEW
BASE=Path('runs/million_1218'); REJ=Path('runs/reject_1218')
OUT=Path(__file__).parent/'repo'
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def publish(path,**data):
    target=OUT/path;target.parent.mkdir(parents=True,exist_ok=True)
    with target.with_suffix('.tmp').open('wb') as fp:np.savez(fp,**data)
    with np.load(target.with_suffix('.tmp'),allow_pickle=False) as f:
        for k,v in data.items():
            assert np.array_equal(f[k],v)
            if f[k].dtype.kind in 'f':assert np.isfinite(f[k]).all()
    target.with_suffix('.tmp').replace(target)
    print(path,target.stat().st_size)
def write(path,x):
    target=OUT/path;target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def manifest(root):
    files=sorted(p for p in (OUT/root).rglob('*') if p.is_file() and p.name!='SHA256SUMS')
    content=''.join(sha(p)+'  '+str(p.relative_to(OUT))+'\n' for p in files)
    (OUT/root/'SHA256SUMS').write_text(content)
def core():
    base=OUT/'million';base.mkdir(exist_ok=True)
    for line in (BASE/'ready.sha256').read_text().splitlines():
        digest,name=line.split()
        assert name.endswith(('.npz','.json')) and '/' not in name
        assert sha(BASE/name)==digest
        shutil.copyfile(BASE/name,base/name)
    info=json.loads((base/'dataset.json').read_text())
    for split in ['train','val','test']:
        total=0; rows=[]
        for fam in info['families']:
            p=base/(fam+'_'+split+'.npz')
            if not p.exists():continue
            with np.load(p,allow_pickle=False) as f:
                a=f['x'];m=f['meta'];n=len(a)
                assert n==info['families'][fam]['totals'][split] and a.shape==(n,3,126) and m.shape==(n,8)
                assert np.isfinite(a).all() and np.isfinite(m).all()
                assert (m[:,2]<m[:,3]).all()
            total+=3*n
            rows.append(pa.table(dict(file=pa.array([str(p.relative_to(OUT))]*(3*n)),
                group_in_file=np.repeat(np.arange(n,dtype='i4'),3),variant=np.tile(np.array([0,1,2],'i1'),n),
                drone_present=np.tile(np.array([False,True,True]),n),
                drone_count=np.column_stack([np.zeros(n),m[:,4],m[:,4]]).astype('i1').ravel(),
                distance_m=pa.array(np.column_stack([np.full(n,np.nan),m[:,3],m[:,2]]).astype('f').ravel(),from_pandas=True),
                snr_db=pa.array(np.column_stack([np.full(n,np.nan),m[:,0],m[:,1]]).astype('f').ravel(),from_pandas=True),
                temperature_c=pa.array(np.repeat(np.where(m[:,5]==-99,np.nan,m[:,5]),3),from_pandas=True),
                relative_humidity_pct=pa.array(np.repeat(np.where(m[:,6]==-99,np.nan,m[:,6]),3),from_pandas=True))))
        assert total==info[split]
        index=pa.concat_tables(rows)
        name='validation' if split=='val' else split
        file=base/(name+'.parquet')
        pq.write_table(index,file,compression='zstd',row_group_size=30000)
        assert pq.read_table(file).equals(index)
        print(split,total,file.stat().st_size)
    with np.load(base/'real.npz') as r:assert r['x'].shape==(11457,126) and set(r['y'])=={0.,1.}
    manifest('million')
    print('CORE READY')
def supplementary():
    records=[];ids=set()
    parts=[('train',440,44),('val',60,30),('sequence',600,45),('cal',96,24),('dynamic',288,36),('pure',144,48),('unseen',288,36),('finalroad',288,36)]
    for name,n,step in parts:
        for j in range(0,n,step):
            split={'train':'train','val':'validation','sequence':'train' if j<540 else 'validation','cal':'calibration','dynamic':'calibration'}.get(name,'test')
            folder='windows' if name in ['train','val'] else name
            rows=[];m=[]
            for k in range(j,min(j+step,n)):
                with np.load(REJ/'cache'/f'{name}_{k:04d}.npz',allow_pickle=False) as f:
                    data=dict(f)
                meta=json.loads(str(data.pop('meta')))
                for z in meta:
                    assert z['seed'] not in ids
                    ids.add(z['seed'])
                    for key in ('sid','sid2','site','source'):z.pop(key,None)
                    assert all('/' not in v and '__' not in v for v in z.values() if isinstance(v,str))
                m.extend(meta)
                rows.append(data)
            data={key:np.concatenate([r[key] for r in rows]) for key in rows[0]}
            assert len(data['fine'])==len(m)
            tags=[0,0,1,1,1] if folder in ['windows','pure'] else [0,1] if folder=='sequence' else [0,1,1]
            assert data['fine'].shape[1]==len(tags)
            path=f'spectral/{folder}/{split}-{j:04}.npz'
            publish(path,**data,meta=np.array(json.dumps(m,separators=(',',':'))),scene_presence=np.array(tags,dtype='i1'))
            records.append(dict(file=path,split=split,groups=len(m),shape=list(data['fine'].shape)))
    assert len(ids)==7992
    real=[];labels=[];weights=[];windows=[];seq_weights=[];groups=[]
    for group,sid in enumerate(SPLIT['train']+NEW+['check_2']):
        with np.load('runs/weak_1218/cache/real_'+sid+'.npz',allow_pickle=False) as f:
            valid=f['valid'].all(1)
            if sid=='check_2':valid[27:]=False
            spec=f['fine'][valid]
        if not len(spec):continue
        pos=np.flatnonzero(valid[:-2]&valid[1:-1]&valid[2:])[::2]
        idx=np.arange(len(valid))[valid]
        if len(pos):
            wins=pos[:,None]+np.arange(3)
            assert (idx[np.searchsorted(idx,wins)]==wins).all()
            windows.append(np.searchsorted(idx,wins)+len(labels))
            seq_weights.extend([50/len(wins)]*len(wins))
        real.append(spec);labels.extend([int(sid in NEW or '__drone__' in sid)]*len(spec))
        groups.extend([group]*len(spec))
        weights.extend([(2 if sid in NEW or sid=='check_2' else 1)/len(spec)]*len(spec))
    y=np.array(labels,dtype='i1')
    w=np.array(weights)
    for label in (0,1):w[y==label]/=w[y==label].sum()
    ix=np.concatenate(windows)
    assert len(y)==3819 and len(ix)==1892 and np.all(y[ix]==y[ix[:,:1]])
    publish('spectral/real/train.npz',fine=np.concatenate(real),y=y,w=w/w.sum(),group=np.array(groups),sequence_indices=ix,sequence_weights=np.array(seq_weights))
    write('spectral/manifest.json',dict(groups=len(ids),real_windows=len(y),real_sequences=len(ix),files=records))
    manifest('spectral')
    print('SPECTRAL READY')
if __name__=='__main__':core();supplementary()
