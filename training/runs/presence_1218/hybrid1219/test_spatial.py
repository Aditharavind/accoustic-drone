"""Deterministic plate checks, burst gaps, missing input and review logic. Run on deeptech."""
from pathlib import Path
import sys, math, json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sound_direction import SoundDirection, BOARDS, array_geometry
from acoustics import Review, empty, agree, AcousticAnalysis
from math_engine import MathematicalDroneEngine, EngineConfig

def run():
    rng = np.random.default_rng(813)
    xyz, c = array_geometry()
    t = np.arange(4000)/16000.
    m=SoundDirection()
    scores=[]
    silence={k:np.zeros((4000,128),'f') for k in BOARDS}
    stamp=1.
    assert m.process(silence,stamp)['direction_status']=='AMBIGUOUS'
    for az,el in [(0,0),(90,18),(177,30),(268,10),(315,40),(359,5),(78,64),(140,-4)]:
        a,b=np.deg2rad([az,el])
        unit=np.array([np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)])
        blocks={}
        for k in BOARDS:
            u = t[:,None]+xyz[k].dot(unit)[None,:]/c+rng.uniform(-.01,.01)
            tone=sum(600*np.sin(2*np.pi*256*j*u+.43*j) / j**.6 for j in range(1,9))
            blocks[k] = (tone+220*rng.normal(size=tone.shape)).astype('f')
        stamp+=1.
        assert 'azimuth_deg' not in m.process(blocks,stamp)
        stamp+=.5
        q=m.process(blocks,stamp)
        print('plane',az,el,q['direction_status'],q.get('azimuth_deg'),q.get('elevation_deg'))
        assert q['direction_status']=='SOUND'
        scores.append([abs((q['azimuth_deg']-az+180)%360-180),abs(q['elevation_deg']-el)])
        stamp+=.5
        assert m.process(silence,stamp).get('azimuth_deg') is None
    assert np.max(scores)<5
    for _ in range(10):
        stamp+=.5
        q=m.process({k:rng.standard_normal((4000,128),dtype='f') for k in BOARDS},stamp)
        assert 'azimuth_deg' not in q, q
    print('Max deviation',np.max(scores,axis=0))
    # No carried-over review through a traffic veto, absence, packet loss or a real alarm.
    r = dict(empty(),state='OK',drone_present=False,dsp_azimuth=0., dsp_elevation=3.,dsp_tone_hz=230.,
             math_diagnostics={'supporting_plates':2})
    r.update(azimuth_deg=359., elevation_deg=3.,dsp_score=.99,dsp_status='POSSIBLE',spatial_valid=True,tone_hz=462.)
    r['acoustic_agreement']=agree(r)
    assert r['acoustic_agreement']
    for change in ({'traffic_veto':True},{'traffic_suppressed':True},{'state':'BLIND'},{'drone_present':True},{'state':'DEGRADED'},{'acoustic_agreement':False}):
        review=Review()
        for i in range(4):
            review.update(r)
            assert r['acoustic_review']==(i==3)
        row={**r,**change}
        review.update(row)
        assert not row['acoustic_review']
        review.update(r)
        assert not r['acoustic_review']
    row={**r,'drone_present':True,'dsp_status':'CLEAR','math_diagnostics':{'spatial_coherence':.86}}
    review=Review()
    review.update(row)
    assert not row['check_traffic']
    review.update(row)
    assert row['check_traffic'] and row['drone_present'] and not row['acoustic_review']
    row['state']='BLIND'
    row['drone_present']=None
    review.update(row)
    assert not row['check_traffic']
    print('PASS tone, wraparound, silence, random noise, discontinuity, review and veto')
if __name__=='__main__':run()
