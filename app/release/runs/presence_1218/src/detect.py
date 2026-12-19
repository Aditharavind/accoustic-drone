"""SkyEar binary acoustic presence service. All deployment paths are relative to the release root."""
import argparse, json, logging, math, os, signal, socket, threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
import numpy as np
import torch
from engine import Detector, DecisionState, WIN
from stream import result, live
from monitor import Monitor, stamp, serve
from recording import load_session
from live import DEFAULT_IPS

def notify(message):
    addr = os.getenv('NOTIFY_SOCKET')
    if addr:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.settimeout(1)
            sock.sendto(message.encode(), '\0'+addr[1:] if addr.startswith('@') else addr)

def warmup(model):
    state = DecisionState(model.config)
    data = np.random.default_rng(9).normal(0,150,(WIN,9)).astype('e')
    for i in range(8):
        row = result(model.step(state,2+i*.5,[data]*3))
        if row['state']!='OK' or row['arrays_used']!=3:
            raise RuntimeError('Warmup failed')
    if result(model.step(state,6,[None]*3))['drone_present'] is not None:
        raise RuntimeError('No signal check failed')

def run():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument('--live',action='store_true')
    action.add_argument('--self-test',action='store_true')
    action.add_argument('--session',type=Path)
    p.add_argument('--windows',action='store_true',help='Emit individual offline decisions')
    p.add_argument('--profile',choices=['baseline','candidate','sensitive'],default='baseline')
    p.add_argument('--bind',default='0.0.0.0')
    p.add_argument('--port',type=int,default=5000)
    routes = p.add_mutually_exclusive_group()
    routes.add_argument('--ips',default=DEFAULT_IPS)
    routes.add_argument('--ports',help='Trusted networks only. Receive on distinct UDP ports by board')
    p.add_argument('--dashboard-port',type=int,default=0)
    p.add_argument('--duration',type=float,default=0)
    p.add_argument('--log-dir',type=Path)
    p.add_argument('--quiet',action='store_true')
    args=p.parse_args()
    if not (1<=args.port<=65535 and 0<=args.dashboard_port<=65535 and 0<=args.duration<math.inf):
        p.error('Check port and duration')
    if not args.live and (args.dashboard_port or args.log_dir or args.duration):
        p.error('Dashboard, logs and duration require --live')
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    if args.self_test:
        for name in ['baseline','candidate','sensitive']:
            warmup(Detector(name))
        print(json.dumps(dict(self_test='pass',profiles=3)))
        return
    model=Detector(args.profile)
    if args.session:
        n=active=blind=alarms=0
        for raw in model.replay(load_session(args.session)):
            row=result(raw)
            n+=1
            blind+=int(row['drone_present'] is None)
            active+=int(row['drone_present'] is True)
            alarms+=int(row['alarm_onset'])
            if args.windows:
                print(json.dumps(row,allow_nan=False))
        print(json.dumps(dict(profile=args.profile,windows=n,active=active,alarm_starts=alarms,unavailable=blind)))
        return
    warmup(model)
    stop=threading.Event()
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,lambda *_:stop.set())
    log=None
    if args.log_dir:
        args.log_dir.mkdir(exist_ok=True,parents=True)
        log=logging.getLogger('presence')
        log.setLevel(logging.INFO)
        log.propagate=False
        log.addHandler(RotatingFileHandler(args.log_dir/'presence.jsonl',maxBytes=5<<20,backupCount=3))
    monitor=Monitor(args.profile)
    server=serve(monitor,args.dashboard_port) if args.dashboard_port else None
    first=True
    try:
        for row in live(model,args,stop):
            row.update(utc=stamp(),profile=args.profile)
            monitor.publish(row)
            line=json.dumps(row,allow_nan=False,separators=(',',':'))
            if not args.quiet:
                print(line,flush=True)
            if log:
                log.info(line)
            notify('READY=1\nWATCHDOG=1' if first else 'WATCHDOG=1')
            first=False
    finally:
        stop.set()
        if server:
            server.shutdown()
            server.server_close()
        logging.shutdown()
if __name__=='__main__':
    run()
