"""Audit training/test separation, rolling decisions and session timestamp mapping."""
import json,csv,hashlib
from datetime import datetime,timedelta
from pathlib import Path
import numpy as np
from reject_net import DEST,digest
from any_mix import SPLIT
from night_mix import NEW

def dataset():
    seen=set();known=set();report={}
    for name,n in [('train',2640),('val',360),('sequence',3600),('cal',384),('dynamic',288),('pure',144),('unseen',288),('finalroad',288)]:
        groups=[]
        for p in sorted((DEST/'cache').glob(name+'_[0-9][0-9][0-9][0-9].npz')):
            with np.load(p) as f:
                m=json.loads(str(f['meta']))
                groups+=m
                for a in f['fine']:
                    key=hashlib.sha256(a.tobytes()).digest()
                    assert key not in known
                    known.add(key)
        seeds={m['seed'] for m in groups}
        assert len(seeds)==len(groups)==n and seen.isdisjoint(seeds)
        seen.update(seeds)
        data=dict(groups=n,first=min(seeds),last=max(seeds))
        if name in ['train','sequence']:
            fit=groups[:3240] if name=='sequence' else groups
            assert set(z['sid'] for z in fit)<=set(SPLIT['train']+['check_2'])
            assert set(z.get('sid2') for z in fit)<=(set(SPLIT['train']+NEW)|{None})
            data.update(fit=len(fit),real=sum(z['real'] for z in fit),multiple=sum(z['count']>1 for z in fit))
        if name in ['val','cal','dynamic']:
            assert set(m['sid'] for m in groups)<=set(SPLIT['calibration']+['check_2'])
        if name in ['pure','unseen','finalroad']:
            assert set(m.get('sid',m.get('site')) for m in groups)<=set(SPLIT['test'])
        report[name]=data
    print('Generated groups',len(known),report)
    (DEST/'audit.json').write_text(json.dumps(report,indent=2))
def review():
    def rows(key):
        with (DEST/(key+'field_comparison.csv')).open() as f:return list(csv.DictReader(f))
    a,b=rows(''),rows('seq_')
    out=[]
    for u,v in zip(a,b,strict=True):
        assert all(u[k]==v[k] for k in ['session','relative_s','arrays_used','prior'])
        session=u['session'].split('_segment')[0]
        timestamp=datetime.strptime(session[-17:],'%Y%m%d_%I%M%S%p')+timedelta(seconds=float(u['relative_s']))
        row=dict(u,**v,end_IST=timestamp.strftime('%H:%M:%S.%f')[:-3])
        if any(row[k]!=row['prior'] for k in ['balanced','strict','confirm','sequence','guarded']):
            out.append(dict(row,drone_present='',vehicle_or_machine='',notes=''))
    if out:
        path=DEST/'review_template.csv'
        with open(path,'w') as fd:
            w=csv.DictWriter(fd,fieldnames=out[0]);w.writeheader();w.writerows(out)
    print('Differences across all profiles',len(out))
if __name__=='__main__':
    import sys
    dataset()
    if '--dataset-only' not in sys.argv:review()
