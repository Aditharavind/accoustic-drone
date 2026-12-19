"""Verify real-time local UDP ingest and loss-of-signal reset with archived sessions."""
import json,subprocess as sp,socket,sys,statistics
from pathlib import Path
root=Path('data_new/tree_1217/test/20261217_field')
d=Path('runs/presence_1218')
out=[]
profile=sys.argv[1] if len(sys.argv)>1 else 'baseline'
prefix='' if profile=='baseline' else profile+'_'
for glob in ['background/R001b*','drone/R008*']:
    source=next(root.glob(glob))
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        s.bind(('127.0.0.1',0))
        port=str(s.getsockname()[1])
    cmd=[sys.executable,'-u',str(d/'src/detect.py'),'--live','--bind','127.0.0.1','--port',port,'--ips','A8=127.0.0.8,B2=127.0.0.2,C9=127.0.0.9','--duration','14.2']
    cmd.extend(['--profile',profile])
    with sp.Popen(cmd,stdout=sp.PIPE,text=True) as p:
        try:
            rows=[json.loads(p.stdout.readline())]
            sp.run([sys.executable,'code/replay_udp.py','--session',str(source),'--host','127.0.0.1','--port',port,'--loopback_src','--duration','11'],check=True,timeout=20)
            rows.extend(json.loads(r) for r in p.stdout)
            assert p.wait(timeout=10)==0
        finally:
            if p.poll() is None:p.terminate()
    active=[r for r in rows if r['arrays_used']==3]
    (d/(prefix+source.name[:4]+'_loopback.json')).write_text(json.dumps(rows,indent=1))
    assert len(active)>=13 and rows[-1]['drone_present'] is None and rows[-1]['state']=='BLIND'
    times=[r['proc_ms'] for r in active]
    assert any(r["drone_present"] for r in active)==glob.startswith("drone"),glob
    out.append(dict(source=source.name,n=len(active),alert=sum(r['drone_present'] for r in active),median_ms=statistics.median(times),peak_ms=max(times),last=rows[-1]['state']))
    print(out[-1])
(d/(prefix+'loopback.json')).write_text(json.dumps(out,indent=2))
