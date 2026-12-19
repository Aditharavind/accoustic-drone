"""Recover only continuous portions before and after the simultaneous three-board outage."""
import numpy as np,json
from pathlib import Path
from skyear.pkt import REC,decode_packets
from detect_presence import MICS
from spatial import D,compute,WIN,HOP,FS
from concurrent.futures import ProcessPoolExecutor
def load(p):
    data=np.memmap(p,dtype=REC,mode='r',shape=p.stat().st_size//REC.itemsize)
    seq=data['p'][:,4:8].copy().view('<u4').ravel()
    where=np.flatnonzero(np.diff(seq.astype('int64'))>20000)+1
    assert len(where)==1
    return data,int(where[0])
def channels(a):
    # Decode in short blocks with packet gaps preserved using the original counters.
    packets=a['p']
    seq=packets[:,4:8].copy().view('<u4').ravel()
    diff=np.diff(seq.astype('int64'))
    assert (diff>0).all() and (diff<=20000).all()
    pos=(seq-seq[0]).astype('int64')
    y=np.zeros((int(pos[-1])+1,4,9),np.float16)
    for i in range(0,len(a),40000):
        z=packets[i:i+40000]
        assert np.all(z[:,:4]==[235,144,85,204])
        sound=z[:,16:].copy().view('<i2').reshape(-1,4,128)
        at=pos[i:i+40000]
        y[at,:,0]=sound.mean(-1,dtype=np.float32)
        y[at,:,1:]=sound[:,:,MICS]
    return y.reshape(-1,9)
def work(args):
    start,end=args
    return compute([a[start*HOP:(end-1)*HOP+WIN] for a in audio])
if __name__=='__main__':
    root=next(Path('field_recordings_20261218').glob('raw*030909PM'))
    arrays=[load(root/(k+'.pkt')) for k in ['A8','B2','C9']]
    t0=min(a['t'][0] for a,j in arrays)
    spans=[]
    for part in (0,1):
        rows=[a[:j] if not part else a[j:] for a,j in arrays]
        starts=[a['t'][0] for a in rows]
        assert np.ptp(starts)<.010
        audio=[channels(a) for a in rows]
        n=1+(min(map(len,audio))-WIN)//HOP
        with ProcessPoolExecutor(14) as pool:groups=list(pool.map(work,[(i,min(i+55,n)) for i in range(0,n,55)]))
        vals={k:np.concatenate([g[k] for g in groups]) for k in groups[0]}
        name='field_'+root.name+'_segment'+str(part+1)
        assert len(vals['valid'])==n
        np.savez(D/'cache'/(name+'.npz'),**vals)
        spans.append(dict(key=name,start=float(min(starts)-t0),end=float(min(a['t'][-1] for a in rows)-t0),n=n))
        print(spans[-1])
    (D/'segments.json').write_text(json.dumps(spans,indent=2))
