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


def load_release(root):
    import hashlib
    os.chdir(root)
    # Validate the code and model files before importing the inference engine.
    manifest = Path("manifest.sha256").read_text().splitlines()
    if hashlib.sha256(Path("manifest.sha256").read_bytes()).hexdigest() != "057fa18afa45cf44beaa363f5a6b56ed013f20038b1ba69d1b03ef8a11b7f619":
        raise ValueError("Unexpected release manifest")
    for line in manifest:
        digest, name = line.split("  ", 1)
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError("Release checksum failed for " + name)
    sys.path[:0] = [str(root / "runs/presence_1218/src"), str(root / "code")]


def hover(folder, fast):
    """A bounded replay from the server archive. Kept separate from microphone input."""
    import contextlib
    with contextlib.ExitStack() as stack:
        files = [stack.enter_context((folder/(k+".pkt")).open("rb")) for k in BOARDS]
        start = time.monotonic()
        for i in range(1, 25):
            for channel, f in enumerate(files, 1):
                data = f.read(2000*1048)
                if len(data) != 2000*1048:
                    raise ValueError("Short hover recording")
                yield i*.5, channel, 2000, data
            if not fast:
                time.sleep(max(0, start+i*.5-time.monotonic()))
            yield i*.5, 0, 0, b""


def packets(source, real_time):
    while True:
        head = source.read(HEADER.size)
        if not head:
            return
        stamp, ix, count = HEADER.unpack(head)
        if not math.isfinite(stamp) or ix > 3 or count > 2400 or bool(ix) != bool(count):
            raise ValueError("Invalid packet batch")
        yield stamp, ix, count, source.read(count*(1040 if real_time else 1048))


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
    analysis = AcousticAnalysis()
    review = Review()
    source = sys.stdin.buffer
    print(json.dumps({"ready": True, "profile": "baseline"}), flush=True)
    hop = 0
    if sys.argv[2] in ("angle", "angle-fast"):
        from sound_demo import angle_demo
        stream = angle_demo(sys.argv[2]=="angle")
    elif sys.argv[2] in ("hover", "hover-fast"):
        folder = root.parents[2]/"data_new/tree_1217/test/20261217_field/drone/R008_134507_HEXA_hover_F200_h5"
        stream = hover(folder, sys.argv[2]=="hover-fast")
    else:
        stream = packets(source, real_time)
    for stamp, ix, count, buf in stream:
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
        extra = empty()
        if late or not any(mask):
            state.reset()
            row = unknown(end, "Check clocks and network latency" if late else "No fresh usable audio")
        else:
            analysis.start(boards, stats, end)
            detail = model.step(state, end, arrays)
            row = result(detail)
            row["traffic_suppressed"] = bool(detail.get("suppressed"))
            # The release only flags suppression for alarms. Its traffic veto also
            # blocks review cues when the baseline has already stayed quiet.
            margins = getattr(state, "interference", ())
            row["traffic_veto"] = bool(len(margins)==3 and
                    min(sorted(margins)[1],margins[-1]+1.) > model.limit)
            if row["state"] in ("OK", "DEGRADED"):
                # Bound optional work. Never carry a late bearing into the next window.
                extra = analysis.finish(started+.345 if real_time else None)
            else:
                extra = empty("DEGRADED")
        elapsed = time.monotonic() - started
        if real_time and elapsed > .5:
            extra = empty()
            row = unknown(end, "Processing deadline missed")
            state.reset()
        row.update(extra)
        review.update(row)
        row.update(boards=stats, proc_ms=round(elapsed*1000, 2), captured_at=stamp,
                   profile="baseline", t_s=end)
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
