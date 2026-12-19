"""SSH standard input to loopback. Refuse concurrent captures. Reject old data before UDP."""
import fcntl, socket, struct, sys, time
from pathlib import Path

FRAME=struct.Struct('!dBH')
LABELS=('unknown','background','car','bus','machinery','drone','multi','truck','motorcycle')
def receive(stream,port,mark=None):
    peers={}
    for n in (8,2,9):
        s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        s.bind(('127.0.0.'+str(n),0))
        s.connect(('127.0.0.1',port))
        peers[n]=s
    late=sent=0
    try:
        print('SKYEAR1',flush=True)
        while True:
            head=stream.read(FRAME.size)
            if not head:break
            stamp,n,count=FRAME.unpack(head)
            if count==0:
                metres=struct.unpack('!H',stream.read(2))[0]
                if n>=len(LABELS) or not mark:raise ValueError('Unknown marker')
                if not -.15 <= time.time()-stamp <= .28:raise ValueError('Marker delayed. Check clocks and network')
                mark(stamp,LABELS[n],metres or None)
                continue
            if n not in peers or not 1<=count<=256:raise ValueError('Invalid array or batch')
            size=1040*count
            batch=stream.read(size)
            if len(batch)!=size:raise EOFError('Truncated audio')
            # Client and host use synchronized wall clocks. Fail closed on clock skew.
            if not -.15 <= time.time()-stamp <= .28:
                late+=count
                if late>=4000:
                    print('Discarding late packets. Check network capacity and both clocks.',file=sys.stderr,flush=True)
                    late=0
                continue
            send=peers[n].send
            view=memoryview(batch)
            for start in range(0,size,1040):
                send(view[start:start+1040])
                sent+=1
    finally:
        for sock in peers.values():sock.close()
    return sent
if __name__=='__main__':
    with (Path.home()/'.skyear-presence.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('A capture client is already attached')
        import json,os,urllib.request
        from field_metrics import save
        os.umask(0o077)
        with urllib.request.urlopen('http://127.0.0.1:8765/livez',timeout=2) as response:
            assert json.load(response)['alive']
        logs=Path(__file__).resolve().parents[4]/'runtime'
        directory=logs/'labels'
        directory.mkdir(parents=True,exist_ok=True)
        path=directory/(str(time.time_ns())+'.jsonl')
        print('Server labels',path,file=sys.stderr)
        with path.open('x') as f:
            def marker(t,label,metres):
                f.write(json.dumps(dict(t=t,label=label,distance_m=metres))+'\n')
                f.flush()
                print('Marked',label,metres or '',file=sys.stderr,flush=True)
            marker(time.time(),'unknown',None)
            try:
                receive(sys.stdin.buffer,43888,marker)
            finally:
                marker(time.time(),'unknown',None)
                time.sleep(.7)
                print('Server field report',path.with_suffix('.summary.json'),save(path,logs),file=sys.stderr)
