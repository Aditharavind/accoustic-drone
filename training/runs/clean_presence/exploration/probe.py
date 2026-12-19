import numpy as np
from scipy.fft import rfft
from scipy.ndimage import uniform_filter1d,maximum_filter1d
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from skyear.presence import window_view
def features(x):
    # half-second Fourier frames: four per decision
    n=len(x)//8000
    v=x[:n*8000].astype('f').reshape(n,8000,9)
    f=rfft(v*np.hanning(8000).astype('f')[None,:,None],axis=1)
    power=np.abs(f)**2
    mix=np.stack([power[:,:,0],power[:,:,1:].mean(2)],-1)
    lp=10*np.log10(mix+1e-8)
    con=lp-uniform_filter1d(lp,31,axis=1)
    # generator lines vs local floor
    gen=maximum_filter1d(con[:,:200],3,axis=1)[:,np.rint(np.arange(3,13)*20.8/2).astype(int)].clip(0,20).mean((1,2))
    def band(lo,hi):
        p=mix[:,lo//2:hi//2].mean(1)
        return 10*np.log10((p[:,0]+1e-8)/(p[:,1]+1e-8))
    coh=np.stack([band(lo,lo+1000) for lo in range(2000,7000,1000)],1)
    coh=np.median(coh,1)
    peaks=np.partition(con[:,300:3000],-10,axis=1)[:,-10:].mean((1,2))
    # power envelope periodicity
    from scipy.fft import irfft
    hi=irfft(f[:, :,1:]*(np.arange(4001)[None,:,None]>=1000),axis=1)
    env=(hi**2).mean(2)
    mod=np.abs(rfft(env,axis=1))
    mod=20*np.log10((mod[:,40:700].max(1)+1e-8)/(mod[:,0]+1e-8))
    return window_view(np.stack([gen,coh,peaks,mod],axis=1),4,1).mean(2)
def process(ps):
    fs=[features(np.load(p,mmap_mode='r')) for p in ps]
    m=min(map(len,fs))
    if m==0:return
    name=ps[0].name[:4] if ps[0].name.startswith('R') else ps[0].parent.name
    z=np.stack([f[:m] for f in fs],1)
    np.save('runs/clean_presence/probes/'+name+'.npy',z)
    x=z.max(1)
    x[:,0]=z[:,:,0].mean(1)
    print(name[:32].ljust(32),'   '.join(' '.join('%4.1f'%k for k in np.percentile(val,[5,50,95])) for val in x.T),flush=True)
if __name__=='__main__':
    root=Path('runs/clean_presence/audio')
    files=[]
    files+=[sorted(p.glob('*.npy')) for p in sorted(Path('features/cache').glob('20*')) if '20261207' not in p.name and '20261114' not in p.name]
    with ProcessPoolExecutor(6) as pool: list(pool.map(process,files))
