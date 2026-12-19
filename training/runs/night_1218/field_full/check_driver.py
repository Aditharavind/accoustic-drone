"""Exercise the startup messages on three loopback addresses. No real hardware is contacted."""
import socket,sys,subprocess as sp,time
from pathlib import Path
root=Path(__file__).resolve().parent
receivers=[]
try:
    for last in (8,2,9):
        s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        s.bind(('127.0.0.'+str(last),38081))
        s.settimeout(15)
        receivers.append(s)
    p=sp.Popen([sys.executable,'-u',str(root/'code/field.py'),'--loopback','--duration','2.5'],cwd=root,stdout=sp.PIPE,text=True)
    try:
        for s in receivers:
            messages=[s.recvfrom(2048)[0] for _ in range(12)]
            assert any(m.startswith(bytes.fromhex('eb903c01')) and int.from_bytes(m[4:6],'big')==38088 for m in messages)
            assert sum(m.startswith(bytes.fromhex('eb9055cc')) for m in messages)>=9
        out=p.communicate(timeout=12)[0]
        assert p.returncode==2 and 'BLIND' in out and 'DRONE ALERT' not in out
        print('Three local startup requests and keepalives verified. No audio returned BLIND.')
    finally:
        if p.poll() is None:p.terminate();p.wait()
finally:
    for s in receivers:s.close()
