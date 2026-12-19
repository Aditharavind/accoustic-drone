"""Fresh-window UDP reader with per-board counters. All health timers use monotonic time."""
import contextlib,ipaddress,socket,threading,time
import numpy as np
from engine import DecisionState,FS,WIN,HOP
from live import ArrayState,Receiver,build_window,PKT_BYTES,MICS
BOARDS=('A8','B2','C9')
STEP=HOP/FS

def mapping(text,ports=False):
    result={}
    for spec in text.split(','):
        key,sep,value=spec.strip().partition('=')
        if not sep or key not in BOARDS or key in result:raise ValueError('Invalid or duplicate board mapping')
        datum=int(value) if ports else str(ipaddress.IPv4Address(value))
        if ports and not 1<=datum<=65535:raise ValueError('Port out of range')
        if datum in result.values():raise ValueError('An input cannot stand for multiple boards')
        result[key]=datum
    return result

class Input(Receiver):
    """Reject wrong sizes and unmapped sources without accumulating per-source logs."""
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw);self.ignored=0
    def _dispatch(self,buf,lens,srcs,now):
        if self.fixed is not None:return super()._dispatch(buf,lens,srcs,now)
        groups={}
        for i,src in enumerate(srcs):
            state=self.by_ip.get(src[0])
            if state is None:self.ignored+=1
            elif lens[i]!=PKT_BYTES:
                with state.lock:state.bad_len+=1
            else:groups.setdefault(state,[]).append(i)
        for st,ids in groups.items():st.ingest(buf[ids,:PKT_BYTES],now,srcs[ids[-1]])

@contextlib.contextmanager
def inputs(args,stop):
    sockets=[];readers=[]
    def bind(port):
        s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        sockets.append(s)
        s.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,8<<20)
        s.bind((args.bind,port))
        s.setblocking(False)
        return s
    try:
        separate=bool(args.ports)
        routes=mapping(args.ports if separate else args.ips,separate)
        boards={k:ArrayState(k,ring_s=4.,max_fill_pkts=400) for k in routes}
        if separate:
            for k,p in routes.items():readers.append(Input(bind(p),fixed=boards[k],stop=stop))
        else:
            readers.append(Input(bind(args.port),by_ip={ip:boards[k] for k,ip in routes.items()},stop=stop))
        for reader in readers:reader.start()
        yield boards,readers
    finally:
        stop.set()
        for reader in readers:
            if reader.is_alive():reader.join(timeout=1)
        for s in sockets:s.close()

class Gate:
    def __init__(self):
        self.last=None
        self.ready=WIN
    def read(self,board,now):
        snap=board.snapshot()
        previous=self.last;self.last=snap
        out={k:int(snap[k]) for k in ('rx','missing','bad_sync','bad_len','dup','late','resyncs')}
        age=now-snap['last_rx'] if snap['last_rx'] is not None else None
        out['age_ms']=None if age is None else round(1000*max(age,0),1)
        def failure(reason,reset=True):
            if reset:self.ready=snap['head']+WIN
            out['status']=reason
            return None,out
        if age is None:return failure('OFFLINE')
        if age>STEP/2:return failure('STALE')
        if previous is not None:
            added=snap['head']-previous['head']
            if previous['resyncs']!=snap['resyncs']:return failure('RESYNC')
            if not added:return failure('STALE')
            # A single packet must never make a stale window appear live.
            if previous['last_rx'] is not None and previous['head']>self.ready-WIN and not .65*HOP<=added<=1.35*HOP:
                return failure('RATE')
        if snap['head']<self.ready:return failure('WARMING',False)
        block=board.latest(WIN)
        if block is None or board.snapshot()['resyncs']!=snap['resyncs']:return failure('RESYNC')
        dead=block[-HOP:].std(0)<1
        out['dead_mics']=int(dead.sum())
        if dead.sum()>=64 or dead[MICS].sum()>=4:return failure('DEAD',False)
        # Packet loss is common to a plate. Reject badly clipped boards before inference.
        x=build_window(block).T.astype('e')
        gap=float((x[:,1:]==0).all(1).mean())
        clipped=float((np.abs(x[:,1:].astype('f'))>=32767).mean())
        out.update(gap_pct=round(100*gap,3),clip_pct=round(100*clipped,3))
        if gap>.10:return failure('LOSS',False)
        if clipped>.01:return failure('CLIPPING',False)
        out['status']='OK' if gap<=.01 else 'LOSSY'
        return x,out

def result(row):
    valid=row['state']!='BLIND'
    return dict(t_s=row.get('t_s'),state=row['state'],drone_present=bool(row['alarm']) if valid else None,
                alarm_onset=bool(row['alarm_onset']) if valid else False,arrays_used=row.get('arrays_used',0),
                baseline_present=bool(row.get('baseline',row['alarm'])) if valid else None,
                additional_detection=bool(row.get('added',False)) if valid else False)
def unknown(t,why):
    return dict(t_s=t,state='BLIND',drone_present=None,baseline_present=None,alarm_onset=False,
                additional_detection=False,arrays_used=0,reason=why)
def live(detector,args,stop):
    state=DecisionState(detector.config);gates={k:Gate() for k in BOARDS}
    start=time.monotonic();tick=start+STEP
    last_mask=None
    with inputs(args,stop) as (boards,readers):
        buffers=[r.sock.getsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF) for r in readers]
        while not stop.wait(max(0,tick-time.monotonic())):
            now=time.monotonic()
            t=round(now-start,3)
            if args.duration and t>=args.duration:return
            for reader in readers:
                if reader.error or not reader.is_alive():raise RuntimeError('UDP receive failure') from reader.error
            arrays=[];stats={}
            for k in BOARDS:
                x,stats[k]=gates[k].read(boards[k],now) if k in boards else (None,dict(status='DISABLED'))
                arrays.append(x)
            mask=tuple(x is not None for x in arrays)
            if last_mask!=mask or now-tick>=STEP:state.reset()
            last_mask=mask
            if not any(mask):
                state.reset();row=unknown(t,'No fresh usable audio')
            else:row=result(detector.step(state,t,arrays))
            elapsed=time.monotonic()-now
            tick+=STEP
            if elapsed>STEP or tick<time.monotonic():
                state.reset();row=unknown(t,'Processing deadline missed')
                tick=time.monotonic()+STEP
            row.update(boards=stats,unmapped_packets=sum(r.ignored for r in readers),receive_buffer_bytes=min(buffers),proc_ms=round(elapsed*1000,2))
            yield row
