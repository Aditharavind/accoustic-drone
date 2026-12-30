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
    bpf=list(Session(SERVER,dict.fromkeys(BOARDS),DEMO,preset="SkyEar 8 BPF").rows())
    if len(bpf)!=len(rows) or not all(r.get('bpf_status')=='READY' and len(r['bpf_features'])==120
            and r.get('lr_drone_score') is not None and r.get('lr_gen_score') is not None
            and r.get('lr_nuis_score') is not None and r.get('lr_far_score') is not None
            and isinstance(r.get('drone_bank_match'), dict)
            and r['bpf_present'] is not None and r['preset']=='SkyEar 8 BPF' for r in bpf):
        raise RuntimeError('SkyEar v5 BPF + 8,640-permutation bank + LRNet v4 verifier unavailable')
    for h,r in zip(rows,bpf):
        if h['bpf_present']!=r['drone_present'] or r['hybrid_present']!=h['drone_present']:
            raise RuntimeError('BPF and Hybrid comparison mismatch')
    if not any(r['drone_present'] for r in bpf[10:29]) or bpf[-1]['drone_present']:
        raise RuntimeError('Unexpected response on the BPF demo')
    bpf_ms=sorted(r['bpf_ms'] for r in bpf)
    proc_ms=sorted(r['proc_ms'] for r in bpf)
    print('PASS  | SkyEar 8 BPF + 8,640-permutation drone bank + LRNet v4 verifier on all 45 windows '
          '(median %.1f ms BPF, %.1f ms total)' % (bpf_ms[len(bpf_ms)//2], proc_ms[len(proc_ms)//2]))
    bpf_v2=list(Session(SERVER,dict.fromkeys(BOARDS),DEMO,preset="SkyEar BPF v2").rows())
    if len(bpf_v2)!=len(bpf) or not all(r['preset']=='SkyEar BPF v2' and r.get('bpf_v2_present')==b['bpf_present'] for r,b in zip(bpf_v2,bpf)):
        raise RuntimeError('SkyEar BPF v2 preset check failed')
    print('PASS  | SkyEar BPF v2 preset (BPF + SVD/Kalman spatial integration) verified on all 45 windows')
    print("Software checks only. Verify physical orientation, range and processing time on site.")

if __name__=="__main__":test()
