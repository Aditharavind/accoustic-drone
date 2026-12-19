"""Run actual array recordings at real time through the application's loopback receiver."""
import os,sys,time,json,subprocess as sp,argparse,statistics
from pathlib import Path
ap=argparse.ArgumentParser()
ap.add_argument('--background',type=Path,required=True)
ap.add_argument('--flight',type=Path,required=True)
ap.add_argument('--seconds',type=int,default=12)
ap.add_argument('--config',default=Path(__file__).with_name('field_config.txt').read_text().strip() if Path(__file__).with_name('field_config.txt').is_file() else 'runs/physics/config.json')
args=ap.parse_args()
assert args.seconds>=8
os.chdir(Path(__file__).resolve().parent)
def run(label,source):
    print('Replaying',source,flush=True)
    p=sp.Popen([sys.executable,'-u','code/field.py','--loopback','--label',label,'--duration',str(args.seconds+2.6),'--config',args.config],stdout=sp.PIPE,text=True)
    try:
        for line in p.stdout:
            print(line.strip(),flush=True)
            if line.startswith('Log '):log=Path(line[4:].strip())
            if line.startswith('Ready for audio'):break
        else:raise RuntimeError('Receiver did not start')
        sp.run([sys.executable,'code/replay_udp.py','--session',str(source),'--port','38088','--loopback_src','--duration',str(args.seconds)],check=True,timeout=args.seconds+20)
        print(p.communicate(timeout=18)[0])
        if p.returncode:raise RuntimeError('Unexpected result for '+label)
    finally:
        if p.poll() is None:p.terminate();p.wait()
    rows=[json.loads(line) for line in log.read_text().splitlines()]
    active=[row for row in rows if row['arrays_used']==3]
    assert len(active)>=2*(args.seconds-4),len(active)
    assert rows[-1]['drone_present'] is None and rows[-1]['state']=='BLIND'
    times=[row['proc_ms'] for row in active]
    return dict(label=label,source=source.name,updates=len(active),alarm_updates=sum(row['drone_present'] for row in active),
                alarm_starts=sum(row['alarm_onset'] for row in rows),peak_ms=max(times),median_ms=statistics.median(times),
                missed_deadlines=sum(t>=500 for t in times),after_stop=rows[-1]['state'],boards=rows[-1]['packets'])
results=[]
for name,source in [('background',args.background),('flight',args.flight)]:
    results.append(run(name,source))
    print(json.dumps(results[-1]),flush=True)
Path('stream_results.json').write_text(json.dumps(results,indent=2))
