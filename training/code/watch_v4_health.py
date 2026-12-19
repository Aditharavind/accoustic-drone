"""Bounded, read-only monitoring of V4 training. Writes only to runs/supervisor."""
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import time
import zipfile
import fcntl

from skyear.gpu_health import sample, skip_reason

OUT = Path('runs/supervisor')
ERROR = re.compile(r'Traceback|out of memory|CUDA error|RuntimeError|Exception:|loss nan|loss inf|Killed', re.I)
ARTIFACTS = ('model.pt', 'tree.pkl', 'metrics.json')


def stat_key(path):
    s = path.stat()
    return s.st_size, s.st_mtime_ns


def snapshot(path, dest):
    # Validate a stable copy in memory. Never load objects from a training process.
    before = stat_key(path)
    if not 0 < before[0] <= 128*1024**2:
        raise ValueError('Unexpected artifact size')
    blob = path.read_bytes()
    if stat_key(path) != before or len(blob) != before[0]:
        return None
    if path.suffix == '.pt':
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            if z.testzip() is not None or not any(n.endswith('/data.pkl') for n in z.namelist()):
                raise ValueError('Incomplete PyTorch archive')
    elif path.suffix == '.pkl':
        if not blob.endswith(b'.'):
            raise ValueError('Incomplete pickle')
    else:
        json.loads(blob)
    sha = hashlib.sha256(blob).hexdigest()
    folder = dest / path.parent.name
    target = folder / (path.stem + '-' + sha[:16] + path.suffix)
    if not target.exists():
        folder.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix+'.part')
        tmp.write_bytes(blob)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != sha:
            raise OSError('Backup checksum mismatch')
        tmp.replace(target)
    return str(target)


def inspect(seen, saved):
    gpu = sample()
    free = shutil.disk_usage('.').free / 1024**3
    mem = int(re.search(r'MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text())[1]) / 1024**2
    alerts = []
    if 'error' in gpu or gpu.get('throttled') or (gpu.get('margin_c') is not None and gpu['margin_c'] <= 1):
        alerts.append('Check GPU telemetry or thermal limit')
    if gpu.get('free_mib', 99999) < 4096 or mem < 12 or free < 10:
        alerts.append('Low capacity')
    jobs = {}
    for path in sorted(Path('runs').glob('*v4*/train.log')):
        folder = path.parent
        lines = path.read_text(errors='replace').splitlines()
        age = int(time.time()-path.stat().st_mtime)
        progress = next((s[:100] for s in reversed(lines) if s.startswith(('step ', 'VAL step ', 'saved', 'tree '))), None)
        complete = (folder/'metrics.json').exists()
        jobs[folder.name] = dict(progress=progress, last_log_seconds=age, metrics_present=complete)
        if any(ERROR.search(s) for s in lines):
            alerts.append(folder.name+' training log contains an error')
        if age > 1800 and not complete:
            alerts.append(folder.name+' log quiet for over 30 minutes, verify process')
        for name in ARTIFACTS:
            src = folder/name
            if not src.exists() or free < 10:
                continue
            key = stat_key(src)
            if key != seen.get(src):
                seen[src] = key
                continue
            if saved.get(src, (None,))[0] == key:
                continue
            try:
                backup = snapshot(src, OUT/'snapshots')
                if backup:
                    saved[src] = (key, backup)
            except Exception as exc:
                alerts.append(f'{src} backup deferred, {exc}')
    return dict(time=datetime.now().astimezone().isoformat(timespec='seconds'), gpu=gpu,
                replay_cpu_reason=skip_reason(gpu), disk_free_gib=round(free,1), ram_available_gib=round(mem,1),
                alerts=alerts, jobs=jobs, backups={str(k):v[1] for k,v in saved.items()})


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/'health.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        seen, saved = {}, {}
        until = time.monotonic()+14*3600
        while time.monotonic() < until:
            try:
                result = inspect(seen, saved)
                payload = json.dumps(result)
                tmp = OUT/'health.json.part'
                tmp.write_text(payload+'\n')
                tmp.replace(OUT/'health.json')
                print(payload, flush=True)
            except Exception as exc:
                print(json.dumps(dict(error=str(exc))), flush=True)
            time.sleep(60)


if __name__ == '__main__':
    main()
