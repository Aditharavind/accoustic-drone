from pathlib import Path
import numpy as np, json, torch
from skyear.hybrid import Hybrid, smooth
from skyear.presence import decisions
from detect_presence import load_session
torch.set_num_threads(4)
config=json.load(open("runs/supervisor/hybrid_day7.json"))
model=Hybrid(config)
for path in sorted(Path('data_new/20261217').glob('*/data/R*')):
    key=path.name[:4]
    out=Path('runs/clean_presence/cache')/key
    arrays=load_session(path)
    print(key,[None if x is None else x.shape for x in arrays],flush=True)
    for i,x in enumerate(arrays):
        if x is not None: np.save(str(out)+f'_{i}.npy',x)
    raw,valid,lost=model.score(arrays)
    np.savez(str(out)+'.npz',raw=raw,valid=valid,lost=lost)
    if raw.size:
        s=smooth(raw)
        a=decisions(s,config['threshold'])
        print(key,valid.sum(0),np.nanpercentile(s,[0,10,50,90,100]).round(2),a.sum(),len(a),sum(np.diff(a.astype(int),prepend=0)>0),flush=True)
