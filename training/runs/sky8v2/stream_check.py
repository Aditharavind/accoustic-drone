"""Drive the actual worker's live protocol with archived full array packets, no physical connection."""
from pathlib import Path
import os,sys,time,json,struct,threading,subprocess, numpy as np
D=Path('runs/sky8v2').resolve()
root=Path('runs/presence_1218/release').resolve()
folder=root.parents[2]/"data_new/tree_1217/test/20261217_field/drone/R008_134507_HEXA_hover_F200_h5"
header=struct.Struct('!dBH')
groups=[np.memmap(folder/(k+'.pkt'),dtype=np.uint8,mode='r',shape=(2000*20,1048))[:,8:] for k in ('A8','B2','C9')]
p=subprocess.Popen([sys.executable,'-IBu',str(D/'gradio/presence_worker.py'),str(root),'live','7','32','v2'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
assert json.loads(p.stdout.readline())['ready']
def feed():
    start=time.monotonic()
    for hop in range(24):
        for j in range(25):
            time.sleep(max(0,start+hop*.5+.02*(j+1)-time.monotonic()))
            if hop<20:
                pos=hop*2000+j*80
                stamp=time.time()
                for ix,g in enumerate(groups):
                    p.stdin.write(header.pack(stamp,ix+1,80)+g[pos:pos+80].tobytes())
                p.stdin.flush()
        if hop in (8,14):
            p.stdin.write(header.pack(45 if hop==8 else 10,4,0))
        p.stdin.write(header.pack(time.time(),0,0))
        p.stdin.flush()
    p.stdin.close()
th=threading.Thread(target=feed)
th.start()
rows=[]
for line in p.stdout:
    r=json.loads(line)
    rows.append(r)
    print(*[r.get(k) for k in ('t_s','temperature_c','state','drone_present','direction_status','whine_status','proc_ms')])
th.join()
assert p.wait(timeout=10)==0
assert len(rows)==24
healthy=[r for r in rows if r['state']=='OK']
assert len(healthy)>=14
assert {r['temperature_c'] for r in healthy if r['temperature_c'] is not None}=={10.,32.,45.}
assert any(r['spatial_valid'] for r in healthy)
assert all(r['whine_score'] is not None for r in healthy)
assert all(r['azimuth_deg'] is None and r['elevation_deg'] is None for r in rows if r['temperature_c'] is None or r['state']=='BLIND')
assert rows[-1]['drone_present'] is None and rows[-1]['whine_score'] is None
print('PASS',len(healthy),'healthy,',sum(r['drone_present'] for r in healthy),'active,',max(r['proc_ms'] for r in healthy),'ms maximum')
