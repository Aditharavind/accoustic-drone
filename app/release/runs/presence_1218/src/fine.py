"""Local spectrum, short-time stability and cross-spectral strength at 4 Hz resolution."""
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import uniform_filter1d
from pathlib import Path
from skyear.presence import WIN,HOP,FS,health
D=Path('runs/weak_1218')
F=1024
N=4000
TAPER=np.hanning(N).astype('f')
def db(a):return 10*np.log10(a+1.e-9)
def local(a,width):return a-uniform_filter1d(a,width,axis=-1)
def frame(arr):
    # Shape [3,32000,9], time-frequency bins are pooled across plates.
    w=np.lib.stride_tricks.sliding_window_view(arr,N,axis=1)[:,::2000,:,:]
    z=rfft(w*TAPER,axis=-1)[...,:F]
    power=np.abs(z)**2
    p=power[:,:,1:,:].mean(2)
    plate=power[:,:,0,:]
    x=db(p)
    mean=x.mean((0,1))
    s=x.mean(0)
    thin=local(s,11)
    broad=local(s,41)
    l=local(db(plate),25)
    # Magnitude of time-averaged cross spectra. No phase sum between plates.
    def corr(a,b):
        top=np.abs(np.mean(a*b.conj(),axis=1))**2
        bot=(np.abs(a)**2).mean(1)*(np.abs(b)**2).mean(1)
        return top/(bot+1e-7)
    inside=corr(z[:,:,1:5],z[:,:,5:]).mean((0,1))
    across=corr(z[:,:,[0,1,4]],z[[1,2,0]][:,:,[0,1,4]])
    mutual=across.mean((0,1))
    u=db(plate.mean(1))-db(p.mean(1))
    # Preserve the pattern of near and adjacent partials for the learned filters.
    y=np.stack([local(mean,101),broad.mean(0),thin.mean(0),broad.max(0),broad.min(0),
        broad.std(0),np.abs(np.diff(thin,axis=0)).mean(0),s.std(0),x.mean(1).std(0),
        l.mean((0,1)),l.mean(0).std(0),u.mean(0),inside,mutual,local(mutual,25),local(inside,25)])
    return y.astype('f')
C=16
def extract(arrays,valid):
    out=np.zeros((len(valid),C,F),'f')
    for i in np.flatnonzero(valid.all(-1)):
        out[i]=frame(np.stack([a[i*HOP:i*HOP+WIN] for a in arrays]).astype('f',copy=False))
    assert np.isfinite(out).all()
    return out
def compute(arrays):
    n=(len(arrays[0])-WIN)//HOP+1
    valid=np.ones((n,3),bool)
    return dict(fine=extract(arrays,valid).astype('e'),valid=valid)
