"""Exercise the packaged launcher and verify local UI readiness in a clean extraction."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

root = Path(sys.argv[1]).resolve()
windows = sys.platform == 'win32'
launcher = ['cmd.exe', '/d', '/c', 'SkyEar360.bat'] if windows else ['bash', 'run_ui.sh']
url = 'http://127.0.0.1:7864/config'
local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
env = dict(os.environ, SKYEAR_NO_WINDOW='1', PORT='7864')
process = subprocess.Popen(launcher, cwd=root, env=env, start_new_session=not windows)
try:
    for _ in range(150):
        code = process.poll()
        if code is not None:
            raise RuntimeError(f'Launcher stopped early with status {code}')
        try:
            with local.open(url, timeout=2) as response:
                config = json.load(response)
        except OSError:
            time.sleep(1)
            continue
        values = [c.get('props', {}).get('value') for c in config['components']]
        if 'This PC · CPU' not in values or 'SkyEar 8 Hybrid' not in values:
            raise ValueError('Missing offline inference controls')
        if 'SkyEar 8 Traffic' not in json.dumps(config, ensure_ascii=False):
            raise ValueError('Missing traffic profile')
        for item in ('SkyEar 8 BPF','BPF TRACKS','SkyEar 8 Field','ARRAY LAYOUT','Save for next run','drone + generator'):
            if item not in json.dumps(config,ensure_ascii=False):
                raise ValueError('Missing control '+item)
        print('PASS  | Offline monitor, Field, Hybrid, Traffic, layout and observer controls', flush=True)
        break
    else:
        raise TimeoutError('Local app failed to start in time')
finally:
    if process.poll() is None:
        if windows:
            subprocess.run(['taskkill.exe', '/PID', str(process.pid), '/T', '/F'], check=False)
        else:
            os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=20)
