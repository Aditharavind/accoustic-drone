"""Restore private HF training assets without requiring any of the recording folders."""
import argparse,hashlib,json,os,shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
REPO='Aditharavind/skyear360-drone-dataset'
def member(folder,kind,rel):
    # HF snapshots are directories of relative symlinks to content-addressed blobs.
    rel=Path(rel)
    if len(rel.parts)!=2 or rel.parts[0]!=kind or rel.name=="..":
        raise ValueError(str(rel))
    base=folder.resolve()
    actual=(base/rel).resolve(strict=True)
    if actual.parent==base/kind:
        return actual
    if (base.parent.name=="snapshots" and base.parent.parent.name=="datasets--"+REPO.replace("/","--")
        and actual.parent==base.parent.parent/"blobs"):
        return actual
    raise ValueError(str(rel))
def verify(folder,kind):
    for line in (folder/kind/'SHA256SUMS').read_text().splitlines():
        required,rel=line.split(maxsplit=1)
        p=member(folder,kind,rel)
        with p.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=required:raise ValueError('Checksum failed for '+rel)
def restore(folder,kind):
    verify(folder,kind)
    if kind=='bpf84':
        from runs.sky8v2.export_bpf import SPLITS
        for group,splits in SPLITS.items():
            dest=ROOT/'runs/sky8v2/bpf84/paired'/group
            dest.mkdir(exist_ok=True,parents=True)
            for split,n in splits.items():
                path=member(folder,kind,f'{kind}/{group}_{split}.npz')
                with np.load(path,allow_pickle=False) as data:
                    meta=json.loads(str(data['meta']))
                    z,x=data['z'],data['x']
                assert len(meta)==n and z.shape==(n,3,11,21) and x.shape==(n,3,11,57)
                assert np.isfinite(z).all() and np.isfinite(x).all()
                for i,m in enumerate(meta):
                    end=11 if m['start'] else 7
                    target=dest/f'{split}_{i+(240 if group=="confirm" else 0):04}.npz'
                    np.savez(target,z=z[i,:,:end],x=x[i,:,:end],meta=json.dumps(m))
        return
    if kind=='million':
        dest=ROOT/'runs/million_1218'
        shutil.copy2(folder/kind/"dataset.json",dest/"dataset.json")
        for item in (folder/kind).glob('*.npz'):
            shutil.copy2(item,dest/item.name)
        return
    if kind in ('hybrid','field400'):
        dest=ROOT/'runs/sky8v2'/kind
        expected=(dict(train=1200,val=400,test=480) if kind=='hybrid'
                  else dict(train=1200,val=320,generator=240,range400=240))
        dest.mkdir(exist_ok=True)
        sizes={}
        if kind=='field400' and (folder/kind/'confirm_generator.npz').exists():
            expected.update(confirm_generator=120,confirm_range400=120)
        for key in expected:
            confirm=key.startswith('confirm_')
            target=dest/'confirm' if confirm else dest
            target.mkdir(exist_ok=True)
            stem=key.removeprefix('confirm_')
            with np.load(folder/kind/(key+'.npz'),allow_pickle=False) as f:
                info=json.loads(str(f['meta']))
                sizes[key]=len(info)
                z=f['z']
                for i,m in enumerate(info):
                    arr=z[i,:,:11 if m['start'] else 7]
                    assert arr.shape[-1]==21 and np.isfinite(arr).all()
                    np.savez(target/f'{stem}_{i+240 if confirm else i:04}.npz',meta=json.dumps(m),z=arr)
        assert sizes==expected
        (dest/'complete.json').write_text(json.dumps({k:v for k,v in sizes.items() if not k.startswith('confirm_')}))
        return
    source=json.loads((folder/kind/'manifest.json').read_text())
    for name,s in source.items():
        dest=ROOT/'runs/sky8v2'/s['source']
        if s['source'] not in ('motor','hard','scenes') or s['split'] not in ('train','val','test'):raise ValueError(name)
        member(folder,kind,name)
        dest.mkdir(exist_ok=True)
        with np.load(folder/name,allow_pickle=False) as f:
            x=f['x']
            meta=json.loads(str(f['meta']))
            assert x.shape==(s['groups'],3,6,896) and np.isfinite(x).all() and len(meta)==len(x)
            for i in range(0,len(x),80):
                rows=meta[i:i+80]
                for m in rows:
                    # The producer already audited source separation before stripping file IDs.
                    m['background']=s['split']+'_deidentified'
                    for rotor in m['rotors']:
                        if rotor['recorded']:rotor['recording']=s['split']+'_deidentified'
                block=s['original_start']+i//80
                path=dest/f"{s['split']}_{block:03}.npz"
                if path.exists():
                    with np.load(path,allow_pickle=False) as old:assert np.array_equal(old['x'],x[i:i+80])
                    continue
                np.savez(path,x=x[i:i+80],meta=json.dumps(rows))
    for k in ('motor','hard','scenes'):
        dest=ROOT/'runs/sky8v2'/k
        split={part:len(list(dest.glob(part+'_*.npz'))) for part in ('train','val','test')}
        (dest/'COMPLETE').write_text(json.dumps({k:v for k,v in split.items() if v}))
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('kind',choices=['sky8v2','hybrid','field400','bpf84','million'])
    cli.add_argument('--local',type=Path,help='Use a local copy of the dataset root')
    cli.add_argument('--revision',default='main')
    args=cli.parse_args()
    folder=args.local
    if folder is None:
        from huggingface_hub import snapshot_download
        folder=Path(snapshot_download(repo_id=REPO,repo_type='dataset',revision=args.revision,allow_patterns=args.kind+'/*'))
    restore(folder,args.kind)
    print('Verified and restored',args.kind)
