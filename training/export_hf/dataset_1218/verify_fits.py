"""Check the exact compact features and verify the two archived model histories."""
import json,hashlib,math
from pathlib import Path
from collections import Counter
import numpy as np
base=Path('runs/million_1218')
root=Path(__file__).parent
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(path.read_text())
out={}
meta=read(base/'dataset.json')
for name in ('mlp','transformer'):
    cfg=read(base/name/'config.json')
    hist=read(base/name/'log.json')
    assert cfg['dataset_sha256']==sha(base/'dataset.json')==sha(root/'repo/million/dataset.json')
    assert cfg['sha256']==sha(base/name/'model.pt')
    assert [r['epoch'] for r in hist]==list(range(1,15))
    assert cfg['validation']['epoch']==max(hist,key=lambda r:r['selection'])['epoch']
    out[name]=dict(parameters=cfg['parameter_count'],epochs=len(hist),selected=cfg['validation']['epoch'],seconds=round(sum(r['seconds'] for r in hist),2))
ex=Path('runs/reject_1218')
hist=read(ex/'training.json')
assert len(hist)==20 and max(hist,key=lambda r:r['score'])['sha256']==sha(ex/'traffic.pt')
out['filter']=dict(epochs=len(hist),seconds=round(sum(r['seconds'] for r in hist),2),selected=max(hist,key=lambda r:r['score'])['epoch'])
out['data']=dict(train=meta['train'],groups=meta['train']//3,validation=meta['val'],test=meta['test'],real=meta['real'])
print(out)
(root/'fits_verified.json').write_text(json.dumps(out,indent=2))
