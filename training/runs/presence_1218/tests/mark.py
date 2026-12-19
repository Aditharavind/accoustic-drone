import sys,io,tempfile,json,datetime,time
from pathlib import Path
sys.path.insert(0,'runs/presence_1218/laptop')
from connect import marker
from gateway import receive
from field_metrics import save
events=[]
def store(t,label,m):events.append(dict(t=t,label=label,distance_m=m))
for spec in ['bad','drone -1','car 300','drone 76543','drone 2 3']:
    try:marker(spec)
    except ValueError:continue
    raise AssertionError(spec)
receive(io.BytesIO(b''.join(marker(s) for s in ['car','drone 250','unknown','multi 500','unknown'])),38731,store)
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)
    for i,r in enumerate(events):r['t']=10*i
    marks=path/'labels.jsonl'
    marks.write_text(''.join(json.dumps(r)+'\n' for r in events))
    with (path/'presence.jsonl').open('w') as f:
        for j in range(80):
            stamp=datetime.datetime.fromtimestamp(j*.5,datetime.timezone.utc).isoformat()
            row=dict(utc=stamp,proc_ms=0,drone_present=None if j>=60 else 26<=j<=50,alarm_onset=j==26,state='BLIND' if j>=60 else 'OK',profile='baseline')
            f.write(json.dumps(row)+'\n')
    x=save(marks,path)
    assert len(x)==3 and x[0]['any_alert'] is False and x[1]['any_alert'] is True and x[1]['first_active_s']==3 and x[1]['distance_m']==250 and x[2]['any_alert'] is None and x[2]['blind']==16
    print(x)
