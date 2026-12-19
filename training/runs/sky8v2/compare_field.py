import json
import numpy as np
from train_hybrid import D,peak
def field():
    cfg=json.loads((D/'hybrid.json').read_text())
    report={}
    with np.load(D/'recorded_scores.npz') as data:
        for key,z in data.items():
            if key=='R001':key='R001b'
            good=(z[:,1]>0)
            base=z[:,3]>0
            boost=peak(z[None],cfg)[0]>cfg['threshold']
            new=base|boost
            first=lambda q:float(z[np.argmax(q),0]) if q.any() else None
            report[key]=dict(n=len(z),good=int(good.sum()),baseline=int(base.sum()),hybrid=int(new.sum()),
                            first_baseline=first(base),first_hybrid=first(new))
            print(key,len(z),int(base.sum()),int(new.sum()),first(base),first(new))
    (D/'field_results.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':field()
