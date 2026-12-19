"""Read-only monitoring of the original V5 jobs. Own retry has an isolated output directory."""
import os,sys,time,json,subprocess as sp,fcntl,datetime as dt
from pathlib import Path
from skyear.gpu_health import sample,skip_reason

root=Path('runs/night_1218')
retry=root/'recovery_s2'
retry.mkdir(exist_ok=True)
tz=dt.timezone(dt.timedelta(hours=5,minutes=30))
def now():
    return dt.datetime.now(tz)
def event(msg):
    line=f"- {now():%d %b %H:%M:%S} IST | {msg}\n"
    print(line,flush=True)
    with open('CONTEXT.md','a') as f:
        f.write(line)
def tail(p):
    if not p.exists():return ''
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-4096))
        return f.read().decode(errors='replace').strip().split('\n')[-1][:160]
def store(p,d):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2))
    tmp.replace(p)
def active():
    proc=sp.check_output(['ps','-u',str(os.getuid()),'-o','comm=,args='],text=True)
    return [s for s in proc.splitlines() if s.startswith('python') and 'cache_v5' in s and 'train.py' in s]
def state(p,commands,seed):
    desc=tail(p/'train.log')
    status='completed' if (p/'model.pt').exists() else 'running' if any(f'--seed {seed} ' in s for s in commands) else 'OOM' if 'out of memory' in desc else 'inactive'
    return dict(status=status,latest=desc)
def launch():
    params=[sys.executable,'-u','code/train.py','--cache','features/cache_v5','--fold','all','--seed','2','--steps','6000','--bs','192','--synth','0.5','--feat','wide_v3','--render','v3','--out',str(retry)]
    with (retry/'train.log').open('a') as f:
        return sp.Popen(params,stdout=f,stderr=sp.STDOUT)
def assess():
    with (retry/'evaluation.log').open('a') as f:
        return sp.Popen(['/bin/bash','code/night_v5_eval.sh'],stdout=f,stderr=sp.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
lock=(root/'monitor.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
deadline=dt.datetime(2026,12,18,10,tzinfo=tz)
cutoff=deadline-dt.timedelta(hours=3)
job=None
evaluation=None
ok=0
last={}
attempt=retry/'attempt.json'
event('Overnight monitoring started. See runs/night_1218/status.json for the heartbeat and recent V5 log lines.')
while True:
    commands=active()
    gpu=sample()
    v5=[state(Path(f'runs/all_v5_s{i}'),commands,i) for i in range(3)]
    for i,d in enumerate(v5):
        if last.get(i)!=d['status']:
            event(f"Original V5 seed {i} status is {d['status']}.")
            last[i]=d['status']
    reason=skip_reason(gpu)
    if not reason and gpu['free_mib']<32768:reason='under 32 GiB free'
    if not all(d['status']=='completed' for d in v5[:2]):reason='waiting for original seeds 0 and 1'
    if commands:reason='V5 trainer already running'
    if v5[2]['status']=='completed':reason='original seed 2 completed'
    if now()>=cutoff:reason='retry start window closed'
    ok=0 if reason else ok+1
    if not attempt.exists() and not (retry/'model.pt').exists() and ok>=3 and not active():
        store(attempt,dict(at=now().isoformat(),gpu=gpu))
        job=launch()
        event(f'V5 seed 2 independent retry launched at batch 192, PID {job.pid}.')
    if job is not None and job.poll() is not None:
        event(f'V5 retry ended with exit code {job.returncode}. See runs/night_1218/recovery_s2/train.log.')
        job=None
    if (retry/'model.pt').is_file() and not (retry/'eval.started').exists() and Path('code/night_v5_eval.sh').is_file():
        (retry/'eval.started').touch()
        evaluation=assess()
        event('Comparing the isolated V5 retry on CPU with site calibration, using the same Dec 17 development split.')
    if evaluation is not None and evaluation.poll() is not None:
        event(f'V5 recovery evaluation exited with code {evaluation.returncode}. See runs/night_1218/recovery_s2/evaluation.log and comparison.md.')
        evaluation=None
    stages={p.name:tail(p) for p in root.glob('*.log') if p.name!='monitor.log'}
    count=len(list((root/'blocks').glob('*.npz')))
    data=dict(at=now().isoformat(),until=deadline.isoformat(),v5=v5,gpu=gpu,retry=tail(retry/'train.log') if attempt.exists() else reason or 'checking capacity',blocks=count,target=1024,progress=stages,download=tail(Path('runs/physics/download_status.json')))
    try:
        data['download']=json.loads(Path('runs/physics/download_status.json').read_text())
    except (ValueError,OSError):pass
    store(root/'status.json',data)
    if now()>=deadline and job is None and evaluation is None:
        event(f"Morning status saved with {count} generated blocks. V5 retry attempted = {attempt.exists()}. See runs/night_1218/status.json and reports/NIGHT_1218.md.")
        break
    time.sleep(30)
