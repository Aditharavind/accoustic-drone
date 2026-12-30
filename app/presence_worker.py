"""Isolated stdin/stdout bridge for the checked SkyEar presence release."""
import json
import math
import os
from pathlib import Path
import platform
import struct
import sys
import time

HEADER = struct.Struct("!dBH")  # timestamp, 1-based array (0 ends a hop), packet count
BOARDS = ("A8", "B2", "C9")


TEMP_ID = 4
LEARN_ID = 5

def temperature_c(value):
    value = float(value)
    if not math.isfinite(value) or not -10 <= value <= 55:
        raise ValueError("Air temperature must be between -10 and 55 °C")
    return round(value, 1)


def load_release(root):
    import hashlib
    os.chdir(root)
    # Validate the code and model files before importing the inference engine.
    manifest = Path("manifest.sha256").read_text().splitlines()
    if hashlib.sha256(Path("manifest.sha256").read_bytes()).hexdigest() != "d6593d4d31fb392d113ccd460840d453db36d9b5bf7f71054d4432418502b51d":
        raise ValueError("Unexpected release manifest")
    for line in manifest:
        digest, name = line.split("  ", 1)
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError("Release checksum failed for " + name)
    sys.path[:0] = [str(root / "runs/presence_1218/src"), str(root / "code")]


def classify(model, state, end, arrays):
    # Compute the costly spectral features once and share them with the hybrid layer.
    from stream import result
    batches=model.obs(arrays)
    if batches is None:
        state.reset()
        from stream import unknown
        return unknown(end,"No complete window"),None
    now={name:value[0] for name,value in batches.items()}
    detail=model.update(state,end,now)
    row=result(detail)
    row["traffic_suppressed"]=bool(detail.get("suppressed"))
    v=getattr(state,"interference",())
    row["traffic_veto"]=bool(len(v)==3 and min(sorted(v)[1],v[-1]+1.)>model.limit)
    return row,(now['pred'],now['fine'],now['margin'],detail.get('score'))


def demo(root,fast,selected,model,state,whine,rotor):
    """Score synthetic audio through the same window and ensemble as the microphones."""
    import numpy as np
    from stream import result
    from acoustics import empty
    with np.load(root.parent/'demo.npz', allow_pickle=False) as f:
        data=f['audio'].astype('e')
    start=time.monotonic()
    for i in range(0,data.shape[1]-32000+1,8000):
        end=2+i/16000
        if not fast:time.sleep(max(0.,start+end-time.monotonic()))
        a=[x[i:i+32000] if selected & (1<<k) else None for k,x in enumerate(data)]
        t0=time.monotonic()
        rotor.start(a,end)
        row,inputs=classify(model,state,end,a)
        whine.observe(row,a,end)
        whine.combine(row,inputs,end)
        rotor.finish(row,end)
        row.update(empty("REDUCED_DEMO"), acoustic_review=False,
                   bpf_v2_spatial_added=False, bpf_v2_present=row.get("bpf_present"))
        row.update(proc_ms=round(1000*(time.monotonic()-t0),2), profile='hybrid' if whine.fusion is not None else 'baseline',
                   captured_at=time.time(), t_s=end,
                   boards={k:dict(status="OK" if a[j] is not None else "DISABLED") for j,k in enumerate(BOARDS)})
        print(json.dumps(row,allow_nan=False),flush=True)


def packets(source, real_time):
    while True:
        head = source.read(HEADER.size)
        if not head:
            return
        stamp, ix, count = HEADER.unpack(head)
        if real_time and ix == TEMP_ID and not count:
            yield temperature_c(stamp), ix, 0, b""
            continue
        if real_time and ix == LEARN_ID and not count:
            yield max(5.0, min(60.0, float(stamp))), ix, 0, b""
            continue
        if not math.isfinite(stamp) or ix > 3 or count > 2400 or bool(ix) != bool(count):
            raise ValueError("Invalid packet batch")
        yield stamp, ix, count, source.read(count*(1040 if real_time else 1048))


class WhineChannel:
    """Auxiliary scores and temporal voting for a selected presence preset."""
    def __init__(self, enabled, detector, traffic=False, field=False):
        self.fusion=None
        self.status="OFF"
        self.monitor=None
        self.preset="SkyEar 8 Field" if field else "SkyEar 8 Traffic" if traffic else "SkyEar 8 Hybrid" if enabled else "SkyEar 8"
        self.disabled="DISABLED"
        if enabled:
            try:
                from whine_net import WhineMonitor
                self.monitor=WhineMonitor()
                from hybrid import Fusion
                self.fusion=Fusion(Path(__file__).resolve().parent,detector,traffic,field)
                self.status="READY"
            except Exception as exc:
                print("Whine unavailable:",exc,file=sys.stderr,flush=True)
                self.disabled="ERROR"
                self.status="ERROR"

    def combine(self,row,data,end):
        row["hybrid_status"]=self.status
        if self.fusion is None:
            return
        if row["state"]!="OK" or row.get("whine_score") is None:
            self.fusion.reset()
            row["hybrid_status"]="WAITING" if self.monitor else "ERROR"
            return
        try:
            self.fusion.update(row,data,end)
        except Exception as exc:
            self.fusion=None
            self.status=row["hybrid_status"]="ERROR"
            print("Fusion unavailable, using SkyEar 8:", exc, file=sys.stderr, flush=True)

    def observe(self, row, arrays, end):
        row.update(whine_score=None,whine_status=self.disabled,preset=self.preset,release="9.9.0")
        if self.monitor is None:
            return
        if row["state"]!="OK" or not all(x is not None for x in arrays):
            self.monitor.reset()
            row["whine_status"]="DEGRADED" if row["state"]=="DEGRADED" else "UNAVAILABLE"
            return
        try:
            row.update(self.monitor.update(arrays,end))
        except Exception as exc:
            print("Whine inference disabled:",exc,file=sys.stderr,flush=True)
            self.monitor=None
            self.disabled=row["whine_status"]="ERROR"


def main():
    root = Path(sys.argv[1]).resolve()
    real_time = sys.argv[2] == "live"
    selected = int(sys.argv[3])
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    load_release(root)
    from acoustics import AcousticAnalysis, Review, empty
    import numpy as np
    import torch
    from engine import Detector, DecisionState
    from detect import warmup
    from stream import ArrayState, Gate, result, unknown
    is_arm64 = platform.machine().lower() in ("aarch64", "arm64")
    torch.set_num_threads(1 if is_arm64 else 3)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    model = Detector("baseline")
    warmup(model)
    state = DecisionState(model.config)
    boards = [ArrayState(k, ring_s=4., max_fill_pkts=400) for k in BOARDS]
    gates = [Gate() for _ in boards]
    last_mask = None
    from acoustics import Climate
    temp = temperature_c(sys.argv[4] if len(sys.argv)>4 else 32.)
    version=sys.argv[5] if len(sys.argv)>5 else "v2"
    if version not in ("v1","v2","traffic","field","bpf","bpf_v2"):
        raise ValueError("Unknown offline preset")
    whine=WhineChannel(version!="v1",model,traffic=version=="traffic",field=version=="field")
    from rotor_vote import RotorMonitor
    rotor=RotorMonitor(Path(__file__).resolve().parent,active=version in ("bpf","bpf_v2"),enabled=version!="v1")
    if version=="bpf":whine.preset="SkyEar 8 BPF"
    elif version=="bpf_v2":whine.preset="SkyEar BPF v2"
    import array_layout
    layout=array_layout.decode(json.loads(sys.argv[6])) if len(sys.argv)>6 else array_layout.factory()
    # On ARM64 (Jetson) live CPU runs, skip legacy 260-380 ms OriginalDSP by default so the 500 ms real-time budget
    # stays well under 200 ms while preserving full 384-mic SoundDirection, SteeredBeamformer, BPF+Bank & LRNet v4.
    enable_dsp = not (real_time and is_arm64 and os.environ.get("SKYEAR_ENABLE_DSP") != "1")
    enable_nf = bool(real_time and os.environ.get("SKYEAR_DISABLE_NF") != "1")
    climate = Climate(temp, layout, enable_dsp=enable_dsp, enable_nf=enable_nf)
    bf_epoch = climate.epoch
    if version!="v1":
        try:
            from beam384 import SteeredBeamformer
            rotor.set_beamformer(SteeredBeamformer(temp, layout))
        except Exception as exc:
            print("384-mic steered beamformer unavailable, using broadside ch0:", exc, file=sys.stderr, flush=True)
    # Warm up auxiliary live models before signaling ready so hop 4 (t=2.0 s) never hits cold-start lag.
    if real_time:
        try:
            warm9 = [np.zeros((32000, 9), dtype=np.float32) for _ in BOARDS]
            if whine.monitor is not None:
                whine.monitor.update(warm9, 0.0)
                whine.monitor.reset()
            if rotor.rule is not None:
                rotor._measure(warm9, None)
            active_names = tuple(k for i, k in enumerate(BOARDS) if selected & (1 << i))
            sd = climate.active.engines.get("direction") if climate.active else None
            if sd is not None and len(active_names) >= 2:
                from sound_direction import make_engine
                sd.engine = make_engine(active_names, sd.temperature, sd.layout)
                sd.names = active_names
        except Exception:
            pass
    review = Review()
    nf_v2_streak = 0
    v2_last_alarm = False
    v2_locked = False
    v2_coast = 0
    v2_clear_streak = 0
    source = sys.stdin.buffer
    print(json.dumps({"ready": True, "profile": "hybrid" if whine.fusion is not None else "baseline"}), flush=True)
    hop = 0
    if sys.argv[2] in ("angle", "angle-fast"):
        from sound_demo import angle_demo
        stream = angle_demo(sys.argv[2]=="angle",temp,layout)
    elif sys.argv[2] in ("hover", "hover-fast"):
        return demo(root,sys.argv[2]=="hover-fast",selected,model,state,whine,rotor)
    else:
        stream = packets(source, real_time)
    for stamp, ix, count, buf in stream:
        if ix == TEMP_ID:
            if climate.target != stamp:
                climate.target = stamp
                review = Review()
            continue
        if ix == LEARN_ID:
            climate.start_site_learning(duration_s=stamp)
            review = Review()
            nf_v2_streak = 0
            continue
        if ix:
            if not selected & (1 << (ix-1)):
                continue
            size = 1040 if real_time else 1048
            batch = np.frombuffer(buf, np.uint8).reshape(count, size)[:, -1040:]
            # A bounded batch limits temporary memory on heavily corrupted sequences.
            for i in range(0, count, 128):
                boards[ix-1].ingest(batch[i:i+128], stamp)
            continue
        hop += 1
        end = hop * .5
        started = time.monotonic()
        arrays, stats = [], {}
        for k, gate, board in zip(BOARDS, gates, boards):
            audio, stats[k] = gate.read(board, stamp)
            arrays.append(audio)
        mask = tuple(a is not None for a in arrays)
        if last_mask != mask:
            state.reset()
        last_mask = mask
        late = real_time and not -.15 <= time.time() - stamp <= .40
        if late:
            gates = [Gate() for _ in boards]
            for gate, board in zip(gates, boards):
                gate.ready = board.snapshot()["head"] + 32000
        inputs=None
        analysis = climate.current()
        if analysis is not None and climate.epoch != bf_epoch and version != "v1":
            bf_epoch = climate.epoch
            try:
                from beam384 import SteeredBeamformer
                rotor.set_beamformer(SteeredBeamformer(analysis.temperature, layout))
            except Exception:
                rotor.set_beamformer(None)
        extra = empty()
        full128 = (
            [b.latest(32000) if (stats[b.name]["status"] == "OK" and stats[b.name]["dead_mics"] <= 8) else None for b in boards]
            if (not late and all(mask)) else None
        )
        rotor.start(arrays if not late else [None], end, full128=full128)
        if late or not any(mask):
            state.reset()
            row = unknown(end, "Check processing time and CPU load" if late else "No fresh usable audio")
        else:
            if analysis is not None:
                analysis.start(boards, stats, end)
            row,inputs=classify(model,state,end,arrays)
            if analysis is None:
                extra = empty("RETUNING")
            elif row["state"] in ("OK", "DEGRADED"):
                # Bound optional work. Never carry a late bearing into the next window.
                extra = analysis.finish(started+.345 if real_time else None)
            else:
                extra = empty("DEGRADED")
        # Optional scoring skips a nearly expired frame to preserve the primary alarm.
        if real_time and time.monotonic()-started > .43:
            if whine.monitor is not None:
                whine.monitor.reset()
            row.update(whine_score=None,whine_status="TIMEOUT",preset=whine.preset,release="9.9.0")
        else:
            whine.observe(row,arrays,end)
        whine.combine(row,inputs,end)
        rotor.finish(row,end,started+.455 if real_time else None)
        elapsed = time.monotonic() - started
        if real_time and elapsed > .5:
            extra = empty()
            rotor.clear()
            row = unknown(end, "Processing deadline missed")
            row.update(bpf_status="TIMEOUT",bpf_tracks=[],bpf_present=None)
            whine.observe(row,arrays,end)
            whine.combine(row,None,end)
            state.reset()
        applied = analysis.temperature if analysis is not None else None
        row.update(array_layout=layout,temperature_c=applied, requested_temperature_c=climate.target,
                   climate_epoch=climate.epoch, temperature_source="manual",
                   sound_speed_m_s=round(331.3*math.sqrt(1+applied/273.15),2) if applied is not None else None)
        row.update(extra)
        review.update(row)
        # SkyEar BPF v2: combines SkyEar 8 BPF (12-lakh 500 m + 8,640-perm bank) with
        # 2-hop confirmed Rank-3 SVD + Kalman spatial tracking (gated by neural sanity check).
        nf_spatial_hit = (
            row.get("state") == "OK"
            and not row.get("traffic_suppressed")
            and not row.get("traffic_veto")
            and bool(row.get("nf_tracked"))
            and bool(row.get("nf_site_learned"))
            and row.get("nf_status") == "TRACKING"
            and float(row.get("nf_novelty") or 0.0) >= 1.5
            and float(row.get("nf_confidence") or 0.0) >= 0.50
            and (row.get("lr_drone_score") is None or float(row["lr_drone_score"]) > -3.5)
        )
        nf_v2_streak = nf_v2_streak + 1 if nf_spatial_hit else 0
        bpf_base = row.get("bpf_present")
        spatial_add = bool(nf_v2_streak >= 2 and bpf_base is False)
        row["bpf_v2_spatial_added"] = spatial_add
        raw_v2 = (bool(bpf_base or spatial_add) if bpf_base is not None else None)
        # Track-coupled hysteresis (Acquire -> Lock -> Coast -> Release) for consistent detection:
        # Strict entry (raw_v2) preserves 0% FP; lower keep-alive threshold prevents mid-flight flicker.
        if raw_v2 is None:
            v2_locked = False
            v2_coast = 0
            v2_clear_streak = 0
            row["bpf_v2_present"] = None
            row["bpf_v2_hold"] = False
        elif raw_v2:
            v2_locked = True
            v2_coast = 0
            v2_clear_streak = 0
            row["bpf_v2_present"] = True
            row["bpf_v2_hold"] = False
        elif v2_locked:
            bpf_sc = row.get("bpf_score")
            lr_dr = row.get("lr_drone_score")
            blocked = bool(row.get("traffic_veto") or row.get("traffic_suppressed") or row.get("state") != "OK")
            keep_alive = (
                not blocked and (
                    (bpf_sc is not None and float(bpf_sc) > -1.0)
                    or (lr_dr is not None and float(lr_dr) > 0.5)
                    or bool(row.get("nf_tracked"))
                )
            )
            hard_clear = blocked or (lr_dr is not None and float(lr_dr) < -2.0)
            if keep_alive:
                v2_coast = 0
                v2_clear_streak = 0
            else:
                v2_coast += 1
                v2_clear_streak = (v2_clear_streak + 1) if hard_clear else 0
                if v2_coast > 4 or v2_clear_streak >= 2:
                    v2_locked = False
                    v2_coast = 0
                    v2_clear_streak = 0
            row["bpf_v2_present"] = bool(v2_locked)
            row["bpf_v2_hold"] = bool(v2_locked)
        else:
            row["bpf_v2_present"] = False
            row["bpf_v2_hold"] = False
        if version == "bpf_v2":
            if row["bpf_v2_present"] is not None:
                row["drone_present"] = row["bpf_v2_present"]
                row["additional_detection"] = bool(row["drone_present"] and not row.get("baseline_present"))
            row["alarm_onset"] = bool(row["drone_present"] and not v2_last_alarm)
            v2_last_alarm = bool(row["drone_present"])
        row.update(boards=stats, proc_ms=round(elapsed*1000, 2), captured_at=stamp,
                   profile="hybrid" if whine.fusion is not None else "baseline", t_s=end)
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
