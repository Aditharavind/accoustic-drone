import numpy as np
from scipy.ndimage import uniform_filter1d,maximum_filter1d
from scipy.fft import rfft
from pathlib import Path
import json
root=Path('features/cache')
sids=sorted(root.glob('20261207*'))+[Path('R001'),Path('R008'),Path('R012'),Path('check_2')]
for s in sids:
 if s.name.startswith('R'):p=[Path('runs/clean_presence/cache')/f'{s.name}_{j}.npy' for j in range(3)]
 else:p=[(s if s!=Path('check_2') else Path('runs/traffic_1218/data'))/(k+'.npy') for k in ['A8','B2','C9']]
 ar=[np.load(k,mmap_mode='r') for k in p]
 n=min([16000*60]+list(map(len,ar)))//8000
 x=np.stack([a[:n*8000,0].astype('f') for a in ar])
 y=(abs(rfft(x.reshape(3,n,-1)*np.hanning(8000).astype('f')))**2).mean(0)
 v=10*np.log10(y+1e-6)
 q=v-uniform_filter1d(v,41,axis=1)
 print(s.name,'rms',round(x.std(),1))
 for a in [q.mean(0),np.percentile(q,90,axis=0)]:
  inds=np.flatnonzero((np.arange(len(a))>32)&(np.arange(len(a))<1000)&(a==maximum_filter1d(a,7)))
  i=inds[a[inds].argsort()[::-1][:10]]
  print(' '.join('%d/%d'%(f*2,a[f]) for f in i))
