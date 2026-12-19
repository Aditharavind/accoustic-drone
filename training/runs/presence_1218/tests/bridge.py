"""Use real driver startup, recorded packets, the laptop sender and server adapter, all on loopback."""
import io,socket,threading,time,sys,subprocess as sp
from pathlib import Path
from argparse import Namespace
import torch,array_stream
from stream import live
from engine import Detector
from gateway import receive,FRAME
sys.path.insert(0,'runs/presence_1218/laptop')
from connect import Bridge
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
torch.set_flush_denormal(True)
assert receive(io.BytesIO(FRAME.pack(time.time()-3,8,1)+bytes(1040)),45772)==0
model=Detector('baseline')
source=next(Path('data_new/tree_1217/test/20261217_field').glob('drone/R008*'))
array_stream.CONTROL_PORT=35811
array_stream.AUDIO_PORT=35888
sockets=[]
for n in (8,2,9):
    s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    s.bind(('127.0.0.'+str(n),35811));s.settimeout(2)
    sockets.append(s)
args=Namespace(bind='127.0.0.1',port=45772,ips='A8=127.0.0.8,B2=127.0.0.2,C9=127.0.0.9',ports=None,duration=13)
client=sp.Popen([sys.executable,'-u','-c','from gateway import receive,sys;print(receive(sys.stdin.buffer,45772))'],stdin=sp.PIPE,stdout=sp.PIPE)
capture=Bridge(client.stdin,True)
try:
    assert client.stdout.readline().strip()==b'SKYEAR1'
    it=live(model,args,threading.Event())
    assert next(it)['drone_present'] is None
    capture.start()
    for s in sockets:
        pkts=[s.recvfrom(512)[0] for _ in range(10)]
        assert pkts[0][:4]==bytes.fromhex('eb903c01') and int.from_bytes(pkts[0][4:6],'big')==35888
        assert sum(p[:4]==bytes.fromhex('eb9055cc') for p in pkts)>=9
    replay=sp.Popen([sys.executable,'code/replay_udp.py','--session',str(source),'--host','127.0.0.1','--port','35888','--loopback_src','--duration','9'],stdout=sp.DEVNULL)
    results=list(it)
    assert replay.wait(timeout=3)==0
    assert not capture.error,capture.error
    usable=[r for r in results if r['arrays_used']==3]
    detected=sum(bool(r['drone_present']) for r in usable)
    print('Usable',len(usable),'alerts',detected,'last',results[-1]['state'],'sent',capture.sent,'queue drops',capture.dropped)
    assert detected>0 and len(usable)>=10 and results[-1]['drone_present'] is None
finally:
    for s in sockets:s.close()
    if hasattr(capture,'sock'):capture.stop()
    client.stdin.close()
    assert client.wait(timeout=5)==0
    received=int(client.stdout.readline())
    print('Forwarded',received)
    assert received==capture.sent
