from pathlib import Path
import numpy as np
from detect_presence import load_session
p=Path('runs/clean_presence/audio')
p.mkdir(exist_ok=True)
for d in sorted(Path('data_new/20261217').glob('*/data/R*')):
    if (p/(d.name[:4]+'_2.npy')).exists(): continue
    a=load_session(d)
    for j,x in enumerate(a):
        if x is not None: np.save(p/(d.name[:4]+f'_{j}.npy'),x)
    print(d.name,flush=True)
