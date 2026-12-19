"""Read complete SkyEar sessions from a ZIP snapshot. Never modify incoming files."""
from concurrent.futures import ProcessPoolExecutor
import hashlib,json,mmap,re,struct,tempfile,zlib
from pathlib import Path
from zipfile import ZipFile,is_zipfile
import numpy as np
from detect_presence import load_session
from any_cache import compute
from physics_mix import ROOT

DEST=ROOT/'additional'
HEADER=struct.Struct('<4s5H3I2H')
DATA=struct.Struct('<4sIII')
NAMES={'meta.json','A8.pkt','B2.pkt','C9.pkt'}


def partial(path):
    # Only DEFLATE entries with a signed ZIP data descriptor immediately
    # preceding the next header. Unfinished tails are never decompressed.
    with path.open('rb') as file, mmap.mmap(file.fileno(),0,access=mmap.ACCESS_READ) as view:
        pos=0
        while pos+30<=len(view):
            h=HEADER.unpack_from(view,pos)
            if h[0]!=b'PK\x03\x04':
                break
            name=view[pos+30:pos+30+h[-2]].decode('utf8')
            off=pos+30+h[-2]+h[-1]
            if h[2]==0 and h[7]==0 and name.endswith('/'):
                pos=off
                continue
            if h[2]!=8 or h[3]!=8:
                break
            end=off
            while True:
                end=view.find(b'PK\x07\x08',end)
                if end<0 or end+20>len(view):
                    return
                _,crc,size,raw=DATA.unpack_from(view,end)
                if end-off==size and view[end+16:end+20]==b'PK\x03\x04':
                    break
                end+=4
            yield name,(off,size,crc,raw)
            pos=end+16


def copy_checked(src,member,details,out):
    if details is None:
        with ZipFile(src) as z, z.open(member) as f, out.open('wb') as dst:
            if z.getinfo(member).file_size>2_000_000_000:
                raise ValueError('Oversized entry')
            while block:=f.read(1<<20):
                dst.write(block)
        return
    off,size,crc,raw=details
    if raw>2_000_000_000:
        raise ValueError('Oversized entry')
    with open(src,'rb') as file, out.open('wb') as dst:
        file.seek(off)
        decoder=zlib.decompressobj(-15)
        total=checksum=0
        while size:
            b=file.read(min(size,1<<20))
            if not b:
                raise ValueError('Truncated entry')
            size-=len(b)
            data=decoder.decompress(b,raw-total+1)
            total+=len(data)
            if total>raw:
                raise ValueError('Unexpected size')
            checksum=zlib.crc32(data,checksum)
            dst.write(data)
        if total!=raw or checksum!=crc or not decoder.eof or decoder.unused_data:
            raise ValueError('Bad ZIP entry')


def decode(job):
    src,folder,entries=job
    key=hashlib.sha256(folder.encode()).hexdigest()[:16]
    dst=DEST/(key+'.npz')
    if dst.exists():
        return key
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        root=Path(tmp)
        for name in sorted(NAMES):
            member,details=entries[name]
            copy_checked(src,member,details,root/name)
        meta=json.loads((root/'meta.json').read_text(encoding='utf-8-sig'))
        for board in ('A8','B2','C9'):
            length=(root/(board+'.pkt')).stat().st_size
            if length%1048 or length//1048!=meta['packets'][board]:
                raise ValueError(f'{folder} {board} packet count mismatch')
        arrays=load_session(root)
        values=compute(arrays)
        info=dict(folder=folder,**{k:meta.get(k) for k in ('start_local','type','notes','duration_s','drone_state','drone_model')})
        info['windows']=len(values['x'])
        info['usable']=int(values['valid'].any(1).sum())
        info['crc_checked']=True
        for i,x in enumerate(arrays):
            if x is not None:
                np.save(DEST/f'{key}_{i}.npy',x)
        np.savez(root/'record.npz',info=json.dumps(info),**values)
        (root/'record.npz').replace(dst)
        return info


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    inbox=Path.home()/'Downloads'
    src=inbox/'Dataset main.zip'
    if is_zipfile(src):
        with ZipFile(src) as z:
            listing=[(n,None) for n in z.namelist()]
    else:
        src=next(inbox.glob('Dataset main*.zip.part'))
        listing=list(partial(src))
    groups={}
    for member,details in listing:
        folder,_,name=member.rpartition('/')
        if name in NAMES:
            group=groups.setdefault(folder,{})
            if name in group:
                raise ValueError('Duplicate member')
            group[name]=(member,details)
    jobs=[(src,k,v) for k,v in groups.items() if set(v)==NAMES]
    print(len(jobs),'complete folders to verify',flush=True)
    with ProcessPoolExecutor(4) as pool:
        for item in pool.map(decode,jobs):
            print(item,flush=True)
