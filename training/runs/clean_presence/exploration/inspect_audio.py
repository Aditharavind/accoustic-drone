from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d
from scipy.fft import rfft
def spectrum(path):
    a=np.load(path,mmap_mode='r')[:,0].astype('f')
    w=np.lib.stride_tricks.sliding_window_view(a,8000)[::4000]
    return 10*np.log10(1e-8+np.abs(rfft(w*np.hanning(8000).astype('f')))**2)
def peaks(s):
    top=find_peaks(s,distance=6)[0]
    top=top[top>=30]
    return ' '.join('%d:%d'%(i*2,s[i]) for i in top[np.argsort(-s[top])[:14]])
if __name__=='__main__':
    for p in sorted(Path('runs/clean_presence/audio').glob('*_2.npy')):
        x=np.mean([spectrum(str(p).replace('_2.npy',f'_{i}.npy')).mean(0) for i in range(3)],0)
        if p.name.startswith('R001'): bg=x
        print(p.name,peaks(x-uniform_filter1d(x,51)), '\n   delta',peaks(x-bg))
