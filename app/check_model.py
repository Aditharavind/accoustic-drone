"""Hands-off smoke test using the bundled synthetic machinery and rotor scene."""
import sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from presence_client import SERVER, BOARDS, DEMO, ANGLE_DEMO, Session

def test():
    print("Loading the local ensemble. No microphone or internet connection is needed.",flush=True)
    session=Session(SERVER,dict.fromkeys(BOARDS),DEMO)
    t0=time.monotonic()
    rows=list(session.rows())
    hits=[r['t_s'] for r in rows if r['drone_present'] is True]
    if any(r.get('hybrid_status')!='READY' or r.get('fusion_score') is None or r.get('whine_score') is None or r.get('preset')!='SkyEar 8 Hybrid' for r in rows):
        raise RuntimeError('Whine model missing or unable to score the supplied recording')
    print("PASS  | Hybrid fusion and whine score available on every rotor-demo window")
    if len(rows)!=45 or any(r['state']!='OK' for r in rows):
        raise RuntimeError(f"Incomplete test, got {len(rows)} decisions")
    if not hits or not 6 <= hits[0] <= 16 or rows[-1]['drone_present'] is not False:
        raise RuntimeError("Unexpected result on the supplied test")
    print("PASS  | 45 decisions | first detection at %.1f s | final alert cleared | %.1f s processing" %
          (hits[0],time.monotonic()-t0),flush=True)
    print("Checking the full 3 x 128 channel direction path...",flush=True)
    test_rows=list(Session(SERVER,dict.fromkeys(BOARDS),ANGLE_DEMO,temperature=45.).rows())
    if not all(r.get("temperature_c")==45. and 357<r["sound_speed_m_s"]<358 for r in test_rows):
        raise RuntimeError("Temperature application failed")
    print("PASS  | Manual 45 C setting applied to the angle test")
    angles=[r for r in test_rows if r["spatial_valid"]]
    if len(angles)<16 or any(abs(r["azimuth_deg"]-60)>2 or abs(r["elevation_deg"]-20)>2 for r in angles):
        raise RuntimeError("Angle check failed. Check the plate headings for ambiguity and try the factory layout.")
    if not all(r["dsp_status"] in ("CLEAR","POSSIBLE","CUSTOM_LAYOUT") for r in angles):
        raise RuntimeError("Original DSP could not start. Verify included profiles.")
    print("PASS  | Synthetic plane wave at az 60 degrees, el +20 degrees | %d readings" % len(angles))
    reference=list(Session(SERVER,dict.fromkeys(BOARDS),DEMO,preset="SkyEar 8").rows())
    if [r['drone_present'] for r in reference]!=[r['baseline_present'] for r in rows]:
        raise RuntimeError("Baseline parity failure")
    if any(r['baseline_present'] and not r['drone_present'] for r in rows):
        raise RuntimeError("Hybrid lost a baseline alert")
    print("PASS  | Reference decisions preserved")
    traffic=list(Session(SERVER,dict.fromkeys(BOARDS),DEMO,preset="SkyEar 8 Traffic").rows())
    assert len(traffic)==45 and all(r['preset']=="SkyEar 8 Traffic" and r['hybrid_status']=='READY' for r in traffic)
    assert any(r["drone_present"] for r in traffic) and not traffic[-1]["drone_present"]
    print("PASS  | Offline traffic preset")
    trial=list(Session(SERVER,dict.fromkeys(BOARDS),DEMO,preset="SkyEar 8 Field").rows())
    if len(trial)!=45 or not all(r['preset']=="SkyEar 8 Field" and r['hybrid_status']=="READY"
             and len(r['fusion_inputs'])==17 and 'original_fusion_score' in r for r in trial):
        raise RuntimeError('Field model not loaded')
    if not any(r['drone_present'] for r in trial[10:29]) or trial[-1]['drone_present']:
        raise RuntimeError('Unexpected Field response on rotor demo')
    for h,f in zip(rows,trial):
        expected=(h['drone_present'],f['drone_present'])
        if any((r['hybrid_present'],r['field_present'])!=expected for r in (h,f)):
            raise RuntimeError('Live comparison differs from standalone replay')
    print("PASS  | Field model and matched Hybrid/Field comparison logs")
    beam=list(Session(SERVER,dict.fromkeys(BOARDS),ANGLE_DEMO,preset="SkyEar 8 Beam").rows())
    ready=[r for r in beam if r['state'] in ('OK','DEGRADED')]
    if not ready or not all(r['preset']=="SkyEar 8 Beam" and r.get('beam_status') in ('LEARNING','READY','WARMING') for r in ready):
        raise RuntimeError('Beam fan did not run on the 3 x 128 channel angle test')
    if any(r['drone_present']!=r['hybrid_decision'] for r in ready if r['beam_status']!='READY'):
        raise RuntimeError('Beam preset must keep the Hybrid decision while learning')
    if any(r['hybrid_decision'] and not r['drone_present'] for r in ready):
        raise RuntimeError('Beam preset dropped a Hybrid alert')
    slow=max(r['beam_ms'] for r in ready)
    if slow>400:
        raise RuntimeError('Beam fan too slow: %.0f ms per update' % slow)
    print("PASS  | Experimental Beam preset | %d updates | slowest beam update %.0f ms" % (len(ready),slow))
    print("Software checks only. Verify physical orientation, range and processing time on site.")

if __name__=="__main__":test()
