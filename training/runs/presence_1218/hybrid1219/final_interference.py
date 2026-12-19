from pathlib import Path
import sys, json, time, numpy as np
root=Path.cwd()
sys.path[:0]=[str(root/'windows/SkyEar360'), str(root/'../../climate_1218/src'),str(root/'../../../code')]
import presence_client as c
from sound_demo import render
import os
os.chdir(root/'../../..')
from climate_mix import machine,MACHINES
from traffic_mix import VEHICLES,vehicle
os.chdir(root)
def run(kind):
    seed=205000+list(VEHICLES.keys()).index(kind) if kind in VEHICLES else 206000+MACHINES.index(kind)
    rng=np.random.default_rng(seed)
    n=8*16000
    sig=vehicle(n,rng,kind,True)[0] if kind in VEHICLES else machine(n,rng,kind,True)
    signal=sig/np.std(sig)*900
    def recording(folder,ips,stop,output,replay):
        for stamp,ix,num,buf in render(signal,rng.uniform(0,360),rng.uniform(-5,1),seed=seed,noise=160):
            output.write(c.HEADER.pack(stamp,ix,num))
            output.write(buf)
            if not ix:output.flush()
    c.recording=recording
    s=c.Session(c.SERVER,dict.fromkeys(c.BOARDS),kind)
    rows=list(s.rows())
    assert len(rows)==16 and not s.stderr, s.stderr
    (root/'final_controls'/('hold_'+kind+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(kind,sum(r['state']=='OK' for r in rows),sum(r['drone_present'] is True for r in rows),sum(r['dsp_status']=='POSSIBLE' for r in rows),sum(r['acoustic_review'] for r in rows))
for kind in sys.argv[1:]: run(kind)
