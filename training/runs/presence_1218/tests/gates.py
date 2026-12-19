import numpy as np
from stream import Gate,mapping,ArrayState,HOP,WIN,Input,PKT_BYTES,STEP,BOARDS,result,unknown
from replay_udp import make_packets
import time,socket
for bad,ports in [('A8=127.0.0.1,B2=127.0.0.1',False),('B2=0',True),('A8=22,A8=23',True),('C1=1',True),('C9=65536',True)]:
    try:mapping(bad,ports)
    except ValueError:continue
    raise AssertionError(bad)
def check(mode):
    gate=Gate()
    state=ArrayState('A8',ring_s=4.,max_fill_pkts=400)
    assert gate.read(state,0)[0] is None
    data=np.random.default_rng(823).integers(-220,220,size=(WIN//4,4,128),dtype=np.int16)
    if mode=='DEAD':data[:]=0
    if mode=='LOSS':data[::4]=0
    if mode=='CLIPPING':data[::10]=32767
    seq=np.arange(2**32-5000,2**32-5000+len(data))
    pkt=make_packets(seq,data)
    for chunk in np.split(pkt,4):
        state.ingest(chunk,1.)
    value,info=gate.read(state,1.05)
    print(mode,info['status'])
    assert info['status']==mode and (value is not None)==(mode=='OK')
    if mode!='OK':return
    state.ingest(pkt[-1:],1.5)
    assert gate.read(state,1.55)[1]['status']=='STALE'
    state.ingest(pkt[:1],2.)
    assert gate.read(state,2.05)[0] is None
    assert gate.read(state,3.)[1]['status']=='STALE'
    st=ArrayState('B2',ring_s=4.,max_fill_pkts=400)
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        receiver=Input(sock,by_ip={'127.0.0.2':st})
        broken=pkt[:3].copy()
        broken[0,0]=0
        receiver._dispatch(broken,np.array([1040,1040,100]),[('127.0.0.2',9),('127.0.0.7',9),('127.0.0.2',9)],3.)
        assert st.rx==0 and st.bad_len==1 and st.bad_sync==1 and receiver.ignored==1
for mode in ('DEAD','LOSS','CLIPPING','OK'):check(mode)
# A trickle of live packets has a fresh timestamp but no real-time audio window.
st=ArrayState('C9',ring_s=4.,max_fill_pkts=400)
gate=Gate()
rng=np.random.default_rng(424)
for i in range(10):
    audio=rng.integers(-100,100,size=(1000,4,128),dtype=np.int16)
    st.ingest(make_packets(np.arange(1000)+i*1000,audio),.5*i)
    x,info=gate.read(st,.5*i+.02)
    assert x is None and info['status'] in ('RATE','WARMING')
print('Rate guard passed')
