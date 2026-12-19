from spatial import *
from scipy.signal import find_peaks
from scipy.ndimage import median_filter
from scipy.fft import rfft
eng=make_engine(BOARDS)
folders=sorted(Path('../../../data/20261207_line/drone').glob('0001*'))+sorted(Path('../../../data_new/tree_1217').glob('*/*/*/*'))
for folder in folders:
 audio={k:np.memmap(folder/(k+'.pkt'),dtype=[('t','<f8'),('h','u1',16),('a','<i2',(4,128))],mode='r')['a'] for k in BOARDS}
 specs=[]
 for i in range(0,min(min(map(len,audio.values()))-1999,75000),5000):
    a=np.vstack([v[i:i+2000].reshape(-1,128).T[::8] for v in audio.values()])
    spectra=np.abs(rfft(a*np.hanning(8000).astype('f'))[:,:1800])**2
    specs.append(spectra.mean(0))
 x=10*np.log10(np.median(specs,axis=0)+1e-8)
 y=x-median_filter(x,51)
 idx=find_peaks(y,distance=6)[0]
 print(folder.name[:18], ' '.join(str(i*2)+'/'+str(round(y[i])) for i in sorted([i for i in idx if 40<i<350],key=lambda i:-y[i])[:12]), 'high', ' '.join(str(i*2)+'/'+str(round(y[i])) for i in sorted([i for i in idx if i>=350],key=lambda i:-y[i])[:10]))
