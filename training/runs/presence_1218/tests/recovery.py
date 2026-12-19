"""Exercise watch and restart behavior in a separate service. Never touch the live service."""
import os,subprocess as sub,json,time,socket,urllib.request,tempfile
from pathlib import Path
unit='skyear-presence-recovery-check'
service=Path('runs/presence_1218/release').resolve()
def control(*a,check=True):
    return sub.run(['systemctl','--user',*a,unit],check=check,capture_output=True,text=True).stdout.strip()
def status():
    return dict(line.split('=',1) for line in control('show','-p','ActiveState','-p','NRestarts','-p','SubState').splitlines())
with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as stream,socket.socket() as web:
    stream.bind(('127.0.0.1',0))
    web.bind(('127.0.0.1',0))
    address=web.getsockname()[1]
    web.close()
    sub.run(['systemd-run','--user','--unit='+unit,'--working-directory='+str(service),'-p','Restart=on-failure','-p','RestartSec=3s','-p','WatchdogSec=15s','-p','Type=notify','-p','NoNewPrivileges=true','-p','UMask=0077','-p','LimitCORE=0','--setenv=PATH='+os.environ['PATH'],'--no-block','/bin/bash',str(service/'run.sh'),'--live','--bind','127.0.0.1','--port',str(stream.getsockname()[1]),'--dashboard-port',str(address),'--quiet'],check=True)
    try:
        for i in range(90):
            s=status()
            if s['SubState']=='auto-restart':break
            time.sleep(.2)
        assert s['SubState']=='auto-restart',s
        print('UDP port already in use. Original listener retained. Supervisor retrying.')
        stream.close()
        for i in range(100):
            s=status()
            if s['SubState']=='running' and int(s['NRestarts'])>=1:break
            time.sleep(.2)
        print(s)
        assert s['SubState']=='running' and int(s['NRestarts'])>=1
        with urllib.request.urlopen('http://127.0.0.1:'+str(address)+'/livez',timeout=2) as response:
            d=json.load(response)
            assert d['alive'] and d['drone_present'] is None
    finally:
        control('stop',check=False)
