import csv,json
from pathlib import Path
import numpy as np
from balanced import Detector,read,D
from fusion import series
import torch
torch.set_num_threads(2)
v=read(D/'challenge_events.json')
idx=np.array([row['event'] for row in v['metadata']])
def positives(name):
    a=np.array(v['alerts'][name])
    return a[:,2]&~a[:,0]
diff=positives('sensitive_kalman').astype(int)-positives('sensitive_fixed')
means=np.array([diff[idx==i].mean() for i in range(24)])
ci=np.quantile(np.random.default_rng(2716).choice(means,(10000,24)).mean(1),[.025,.975])
r=dict(gains=int((diff==1).sum()),losses=int((diff==-1).sum()),ci=ci.tolist())
print(r)
(D/'paired.json').write_text(json.dumps(r))
segments=read(D/'segments.json')
start={a['key']:a['start'] for a in segments}
with (D/'field_decisions.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['profile','session','relative_s','drone_present','state','arrays_used','alarm_onset'])
    for mode in ['balanced','sensitive']:
        rec=read(D/(mode+'_recordings.json'))
        det=Detector(mode=='sensitive')
        total=active=blind=deg=0
        for k,row in rec.items():
            if not k.startswith('field_') or not row['windows']:continue
            with np.load(D/'cache'/(k+'.npz')) as data:out=list(series(*det.predict(dict(data)),det.config['threshold']))
            assert row['active']==sum(t['alarm'] for t in out)
            total+=len(out);active+=row['active'];blind+=row['blind'];deg+=row['degraded']
            for t in out:
                w.writerow([mode,k[6:],round(start.get(k,0)+t['t_s'],3),'' if t['state']=='BLIND' else int(t['alarm']),t['state'],t['arrays_used'],int(t['alarm_onset'])])
        print(mode,total,active,blind,deg)
