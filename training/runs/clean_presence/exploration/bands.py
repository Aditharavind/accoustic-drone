from pathlib import Path
import numpy as np
from scipy.fft import rfft
def bands(p):
    a=np.load(p,mmap_mode='r')
    a=a[:len(a)//8000*8000].astype('f').reshape(-1,8000,9)
    v=rfft(a*np.hanning(8000).astype('f')[None,:,None],axis=1)
    p=np.abs(v)**2
    return np.stack([10*np.log10(p[:,lo//2:hi//2].mean(1)+1e-7) for lo,hi in [(300,800),(800,1500),(1500,2500),(2500,3500),(3500,5000),(5000,7000)]],axis=-1)
if __name__=='__main__':
    for group in (Path('runs/clean_presence/audio').glob('*_0.npy'),Path('features/cache').glob('*/A8.npy')):
        for p in sorted(group):
            files=[str(p).replace('_0.npy','_'+str(i)+'.npy').replace('A8.npy',n+'.npy') for i,n in enumerate(['A8','B2','C9'])]
            v=[bands(f) for f in files if Path(f).exists()]
            print(p.name[:4] if p.name.startswith('R') else p.parent.name[:32], '   '.join(' '.join(str(round(k)) for k in np.median(val[:,0]-val[:,1:].mean(1),0)) for val in v),'  pow',' '.join(str(round(k)) for k in np.median(v[-1][:,1:].mean(1),0)))
