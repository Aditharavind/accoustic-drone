import sys
from pathlib import Path
sys.path.insert(0,str(Path("gradio").resolve()))
import time, math, io
from acoustics import Climate
from presence_worker import packets, HEADER, temperature_c, TEMP_ID
from sound_direction import make_engine
from sound_demo import angle_demo
from linecache import getline
c=Climate(10)
for t in (10.,45.,50.,-10.,55.,32.):
    msg=HEADER.pack(t,TEMP_ID,0)
    c.target=next(packets(io.BytesIO(msg), True))[0]
    start=time.monotonic()
    while (a:=c.current()) is None:
        time.sleep(.01)
        assert time.monotonic()-start<15
    speed=331.3*math.sqrt(1+t/273.15)
    dsp=a.engines["dsp"].pipe
    assert abs(dsp.c_sound-speed)<1e-5
    engine=a.engines["direction"]
    assert abs(make_engine(('A8','B2','C9'),engine.temperature).config.speed_of_sound_m_s-speed) < 1e-5
    print(c.epoch,t,round(speed,2),round(time.monotonic()-start,3))
for v in ['nan',56,-20,'inf']:
    try: temperature_c(v)
    except ValueError:continue
    raise AssertionError(v)
print('PASS')
