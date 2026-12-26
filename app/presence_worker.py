"""Isolated stdin/stdout bridge for the checked SkyEar presence release."""
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

HEADER = struct.Struct("!dBH")  # timestamp, 1-based array (0 ends a hop), packet count
BOARDS = ("A8", "B2", "C9")


TEMP_ID = 4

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


def demo(root,fast,selected,model,state,whine):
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
        row,inputs=classify(model,state,end,a)
        whine.observe(row,a,end)
        whine.combine(row,inputs,end)
        row.update(empty("REDUCED_DEMO"), acoustic_review=False)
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
        if not math.isfinite(stamp) or ix > 3 or count > 2400 or bool(ix) != bool(count):
            raise ValueError("Invalid packet batch")
        yield stamp, ix, count, source.read(count*(1040 if real_time else 1048))


class WhineChannel:
    """Auxiliary scores and temporal voting for a selected presence preset."""
    def __init__(self, enabled, detector, traffic=False, field=False, beam=False):
        self.fusion=None
        self.status="OFF"
        self.monitor=None
        self.preset=("SkyEar 8 Beam" if beam else "SkyEar 8 Field" if field else "SkyEar 8 Traffic" if traffic
                     else "SkyEar 8 Hybrid" if enabled else "SkyEar 8")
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
        if row["state"] not in ("OK","DEGRADED") or row.get("whine_score") is None:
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
        row.update(whine_score=None,whine_status=self.disabled,preset=self.preset)
        if self.monitor is None:
            return
        if row["state"] not in ("OK","DEGRADED") or not any(x is not None for x in arrays):
            self.monitor.reset()
            row["whine_status"]="UNAVAILABLE"
            return
        try:
            row.update(self.monitor.update(arrays,end))
        except Exception as exc:
            print("Whine inference disabled:",exc,file=sys.stderr,flush=True)
            self.monitor=None
            self.disabled=row["whine_status"]="ERROR"


class BeamChannel:
    """Experimental beam fan (SkyEar 8 Beam). Runs after the primary alarm inside a time guard.

    Runs 81 steered 128-mic beams (delay-and-sum, or background-covariance MVDR with SKYEAR_BEAM_MVDR=1)
    around the stand. When a beam track has been confirmed for 2 s and does not point at a known loud
    background source, that plate's steered 128-mic waveform replaces its channel 0 and the presence
    ensemble scores it as a second, steered opinion. Broadside Hybrid alerts are never dropped.
    """
    def __init__(self, enabled, layout, temperature, model=None, state_cls=None):
        self.detector=None
        self.status="OFF"
        self.last=False
        self.last_steered=False
        self.model=model
        self.steered_state=None
        self.steered_fusion=None
        self.ring=None
        if not enabled:
            return
        try:
            from beamfan import BeamDecision, BeamDetector, SteeredRing
            self.detector=BeamDetector.create(layout,temperature)
            self.decision=BeamDecision.from_env()
            if model is not None and state_cls is not None:
                self.steered_state=state_cls(model.config)
                # Fusion only: the whine model reads channel 1, which steering leaves unchanged, so the
                # steered opinion reuses the broadside whine score instead of running that model again.
                self.steered_fusion=WhineChannel(True,model,beam=True)
                self.steered_fusion.monitor=None
                self.ring=SteeredRing(self.detector.fan,32000)
            self.status="READY"
        except Exception as exc:
            print("Beam fan unavailable:",exc,file=sys.stderr,flush=True)
            self.status="ERROR"

    def reset_steered(self):
        if self.steered_state is not None:
            self.steered_state.reset()
        if self.steered_fusion is not None and self.steered_fusion.fusion is not None:
            self.steered_fusion.fusion.reset()
        if self.ring is not None:
            self.ring.drop()

    def observe(self, row, boards, stats, end, started, arrays=None):
        if self.status=="OFF":
            return
        row["hybrid_decision"]=row.get("drone_present")
        try:
            self._observe(row, boards, stats, end, started, arrays)
        finally:
            # Follow the final decision on every row, so an alarm that started while the beam fan was
            # learning or unavailable is not reported as a new onset when it becomes ready.
            if row.get("drone_present") is not None:
                self.last=bool(row["drone_present"])

    def _score_steered(self, row, boards, arrays, end, started):
        """Score the steered 128-mic beam of each plate holding a confirmed, non-nuisance beam track."""
        if self.model is None or self.steered_state is None or arrays is None:
            return False, {}
        targets = self.detector.steer_targets()
        if not targets:
            self.reset_steered()
            return False, dict(beam_steered_status="IDLE", beam_steered_present=False)
        if started is not None and time.monotonic()-started>.36:
            self.reset_steered()
            return False, dict(beam_steered_status="TIMEOUT", beam_steered_present=None)
        import numpy as np
        t0 = time.perf_counter()
        steered_arrays = []
        steered_dirs = {}
        for k, board, arr in zip(BOARDS, boards, arrays):
            # Only the plates facing a target: the others would repeat the broadside opinion.
            ch0 = None
            if arr is not None and k in targets:
                ch0 = self.ring.get(k, board.latest, targets[k], end)
            if ch0 is None or len(ch0) != len(arr):
                self.ring.drop(k)
                steered_arrays.append(None)
                continue
            az, el = self.detector.fan.plates[k]["dirs"][targets[k]]
            steered_dirs[k] = [round(az, 1), round(el, 1)]
            s_arr = np.array(arr, copy=True)
            s_arr[:, 0] = np.clip(ch0, -32768.0, 32767.0).astype(s_arr.dtype)
            steered_arrays.append(s_arr)
        if not steered_dirs:
            self.reset_steered()
            return False, dict(beam_steered_status="IDLE", beam_steered_present=False)
        srow, sinputs = classify(self.model, self.steered_state, end, steered_arrays)
        if self.steered_fusion is not None:
            srow.update(whine_score=row.get("whine_score"), whine_threshold=row.get("whine_threshold"),
                        whine_status=row.get("whine_status"))
            self.steered_fusion.combine(srow, sinputs, end)
        steered_present = bool(srow.get("drone_present"))
        meta = dict(
            beam_steered_status="READY",
            beam_steered_present=steered_present,
            beam_steered_score=srow.get("fusion_score"),
            beam_steered_dirs=steered_dirs,
            beam_steered_ms=round(1000*(time.perf_counter()-t0), 1),
        )
        return steered_present, meta

    def _observe(self, row, boards, stats, end, started, arrays=None):
        if self.detector is None:
            row.update(beam_status=self.status,beam_present=None)
            return
        if started is not None and time.monotonic()-started>.40:
            row.update(beam_status="TIMEOUT",beam_present=None)
            return
        from beamfan import HOP
        blocks={k:(board.latest(HOP) if stats.get(k,{}).get("status") in ("OK","LOSSY") else None)
                for k,board in zip(BOARDS,boards)}
        quiet = not (bool(row.get("drone_present")) or self.last_steered)
        try:
            out=self.detector.update(blocks,end,quiet=quiet)
        except Exception as exc:
            print("Beam fan disabled:",exc,file=sys.stderr,flush=True)
            self.detector=None
            self.status="ERROR"
            row.update(beam_status="ERROR",beam_present=None)
            return
        row.update(out)
        steered_present = False
        if out.get("beam_status") == "READY":
            try:
                steered_present, smeta = self._score_steered(row, boards, arrays, end, started)
                row.update(smeta)
            except Exception as exc:
                self.reset_steered()
                row.update(beam_steered_status="ERROR", beam_steered_present=None)
                print("Steered 360 model scoring error:", exc, file=sys.stderr, flush=True)
        else:
            self.reset_steered()
        self.last_steered = bool(steered_present)
        decided,support=self.decision.update(out,end,bool(row.get("drone_present")),steered_present=steered_present)
        row.update(beam_decision=decided,beam_support=support)
        if decided is not None and row.get("drone_present") is not None:
            row["drone_present"]=decided
            row["alarm_onset"]=bool(decided and not self.last)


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
    torch.set_num_threads(3)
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
    if version not in ("v1","v2","traffic","field","beam"):
        raise ValueError("Unknown offline preset")
    whine=WhineChannel(version!="v1",model,traffic=version=="traffic",field=version=="field",beam=version=="beam")
    import array_layout
    layout=array_layout.decode(json.loads(sys.argv[6])) if len(sys.argv)>6 else array_layout.factory()
    beam=BeamChannel(version=="beam",layout,temp,model=model,state_cls=DecisionState)
    climate = Climate(temp,layout)
    review = Review()
    source = sys.stdin.buffer
    print(json.dumps({"ready": True, "profile": "hybrid" if whine.fusion is not None else "baseline"}), flush=True)
    hop = 0
    if sys.argv[2] in ("angle", "angle-fast"):
        from sound_demo import angle_demo
        stream = angle_demo(sys.argv[2]=="angle",temp,layout)
    elif sys.argv[2] in ("hover", "hover-fast"):
        return demo(root,sys.argv[2]=="hover-fast",selected,model,state,whine)
    else:
        stream = packets(source, real_time)
    for stamp, ix, count, buf in stream:
        if ix == TEMP_ID:
            if climate.target != stamp:
                climate.target = stamp
                review = Review()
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
        extra = empty()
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
            row.update(whine_score=None,whine_status="TIMEOUT",preset=whine.preset)
        else:
            whine.observe(row,arrays,end)
        whine.combine(row,inputs,end)
        if row["state"] in ("OK","DEGRADED"):
            beam.observe(row,boards,stats,end,started if real_time else None,arrays=arrays)
        elif beam.status!="OFF":
            beam.reset_steered()
            row.update(hybrid_decision=row.get("drone_present"),beam_status="UNAVAILABLE",beam_present=None)
        elapsed = time.monotonic() - started
        if real_time and elapsed > .5:
            extra = empty()
            row = unknown(end, "Processing deadline missed")
            whine.observe(row,arrays,end)
            whine.combine(row,None,end)
            if beam.status!="OFF":
                row.update(beam_status="TIMEOUT",beam_present=None)
            state.reset()
        applied = analysis.temperature if analysis is not None else None
        row.update(array_layout=layout,temperature_c=applied, requested_temperature_c=climate.target,
                   climate_epoch=climate.epoch, temperature_source="manual",
                   sound_speed_m_s=round(331.3*math.sqrt(1+applied/273.15),2) if applied is not None else None)
        row.update(extra)
        review.update(row)
        row.update(boards=stats, proc_ms=round(elapsed*1000, 2), captured_at=stamp,
                   profile="hybrid" if whine.fusion is not None else "baseline", t_s=end)
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
