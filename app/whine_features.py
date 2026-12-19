"""Shared 2-second feature extractor for recorded and rendered 16 kHz sound."""
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import uniform_filter1d

FS=16000
N=32000
WIN=4000
WIDTH=896
WINDOW=np.hanning(WIN).astype(np.float32)

def features(waves):
    """One physical microphone per plate, no assumption of shared phase."""
    a=np.asarray(waves,dtype=np.float32)
    if a.ndim!=2 or a.shape[1]!=N or not np.isfinite(a).all():
        raise ValueError("Expected [plates,32000] finite samples")
    frames=np.lib.stride_tricks.sliding_window_view(a,WIN,axis=-1)[:,::2000]
    power=np.abs(rfft(frames*WINDOW,axis=-1)[:,:,:2*WIDTH])**2
    db=10*np.log10(power+1e-6)
    avg=db.mean(axis=0)
    line=avg-uniform_filter1d(avg,13,axis=-1)
    broad=avg-uniform_filter1d(avg,57,axis=-1)
    spec=avg.mean(0)
    overall=spec-np.mean(spec[30:900])
    persistent=(line>3).mean(0,dtype='f')
    shape=(WIDTH,2)
    result=np.stack([overall.reshape(shape).mean(1)/28,
                     line.mean(0).reshape(shape).max(1)/8,
                     broad.mean(0).reshape(shape).max(1)/10,
                     persistent.reshape(shape).max(1),
                     (line.std(0).reshape(shape).mean(1)-2)/4,
                     np.abs(np.diff(line,axis=0)).mean(0).reshape(shape).mean(1)/5])
    return np.clip(result,-5,5).astype('f')

def from_arrays(arrays):
    return features([a[:,1] for a in arrays if a is not None])
