"""Within-board beam power and agreement across boards. No inter-board phase alignment."""
from pathlib import Path
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import uniform_filter1d,maximum_filter1d
from skyear.presence import WIN,HOP,FS,health
from skyear.any_drone import features
from skyear.clean_presence import correction
D=Path('runs/kalman_1218')
# Column zero is the recorded mean of 128 channels. The remaining eight are raw mics.
INDEX=np.array([0,18,36,54,73,91,109,127])
table=np.loadtxt(Path(__file__).with_name('geometry.csv'),delimiter=',',skiprows=6)
assert table.shape[0]==128 and np.array_equal(table[:,0],np.arange(1,129))
XY=table[:,1:3]*.001
N=2000
TAPER=np.hanning(N).astype('f')
F=np.arange(625)*FS/N
# Fixed delay-and-sum bank, local to the plate. No bearing is required or reported.
UV=np.array([[0.,0.]]+[[r*np.cos(a),r*np.sin(a)] for r,c in ((.48,6),(.93,12)) for a in np.arange(c)*2*np.pi/c])
STEER=np.exp(2j*np.pi*F[:,None,None]*(UV@XY[INDEX].T)[None,:,:]/343.2).astype('complex64')/8
BANDS=[(6,32),(32,96),(96,220),(220,450),(450,625)]
def db(x):return 10*np.log10(np.maximum(x,1.e-12))
def plate(x):
    # Re-estimate the diffuse noise in every completed 2 s buffer. No future audio.
    z=rfft(x[:,1:].astype('f').reshape(-1,N,8)*TAPER[None,:,None],axis=1)[:,:len(F)].transpose(1,2,0).copy()
    raw=(np.abs(z)**2).mean(1)
    p=raw.mean(-1)
    # Shrink bins near an adaptive spectral floor with bounded Wiener gain.
    noise=uniform_filter1d(np.partition(raw,3,axis=1)[:,3],11,mode='nearest')
    gain=np.clip(1.-.9*noise[:,None]/(raw+1e-7),.20,1.)
    cleaned=z*gain[:,None,:]
    # One steering vector for all frames of a given frequency bin.
    power=np.abs(STEER@cleaned)**2
    beam=power.mean(-1).max(1)
    ratio=db(beam)-db((raw*gain**2).mean(1))
    line=np.clip(db(beam)-uniform_filter1d(db(beam),17),-15,25)
    base=np.clip(db(p)-uniform_filter1d(db(p),17),-15,25)
    spread=db(raw+1e-7).std(1)
    values=[]
    for lo,hi in BANDS:
        sl=slice(lo,hi)
        peak=np.partition(line[sl],-3)[-3:]
        values.extend([ratio[sl].mean(),ratio[sl].std(),np.max(ratio[sl]),line[sl].max(),peak.mean(),
            (line[sl]>5).mean(),spread[sl].mean(),gain[sl].mean(),db(p[sl].mean())-db(p[6:].mean())])
    return np.array(values,'f'),line,base
def agreement(lines):
    # Noncoherently combine aligned frequency peaks. Do not phase-sum free-running clocks.
    q=maximum_filter1d(lines,3,axis=1)
    shared=np.median(q,axis=0)
    out=[]
    for lo,hi in BANDS:
        a=lines[:,lo:hi]
        z=(a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+1e-5)
        corr=(z@z.T)/z.shape[1]
        off=corr[np.triu_indices(len(z),1)]
        peaks=shared[lo:hi]
        out.extend([off.mean() if len(off) else 0.,off.max() if len(off) else 0.,peaks.max(),
             np.partition(peaks,-5)[-5:].mean(),(peaks>6).mean(),np.mean(np.min(q[:,lo:hi],axis=0)>5)])
    return out
def spatial(boards):
    vals,beam,raw=map(np.stack,zip(*(plate(a) for a in boards)))
    return np.r_[vals.mean(0),vals.std(0),agreement(beam),agreement(raw)].astype('f')
def compute(arrays):
    n=max([0]+[1+(len(a)-WIN)//HOP for a in arrays if a is not None])
    x=np.zeros((n,3,126),'f')
    spatial_features=np.zeros((n,150),'f')
    valid=np.zeros((n,3),bool); gaps=np.ones((n,3),'f')
    for j,a in enumerate(arrays):
        if a is None or len(a)<WIN:continue
        ok,lost=health(a)
        valid[:len(ok),j]=ok
        gaps[:len(ok),j]=lost
    for i in range(n):
        parts=[]
        for j in np.flatnonzero(valid[i]):
            a=arrays[j][i*HOP:i*HOP+WIN].astype('f',copy=False)
            if not np.isfinite(a).all():
                valid[i,j]=False
                continue
            parts.append(a)
            x[i,j]=features(a)
        if parts:spatial_features[i]=spatial(parts)
    penalty=correction(arrays,valid) if n else np.empty(0)
    assert np.isfinite(x).all() and np.isfinite(spatial_features).all()
    return dict(x=x,spatial=spatial_features,valid=valid,gaps=gaps,penalty=penalty)
