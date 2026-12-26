"""Evaluate the beam fan on the 17 Dec 2026 field recordings, side by side with Hybrid.

Setup on that day: stand with C9 facing the marker line (bearing 0), B2 at 120 and A8 at 240 degrees,
generator running, no windscreens. Hexa hovering over markers at 20/50/100/150/200 m (distances were
planned, not measured; heights estimated by eye).

Protocol
  site background  beam background from R001 0-33 s (the venue calibration step)
  false alarms     R001 from 33 s to the end (held out from the beam background)
  detections       hexa recordings, every 0.5 s update after the 8 s statistic is full

Caveats printed with the results: one short background only, so false-alarm rates are not measured;
R001 0-30 s was used to train Hybrid/Field and R004/R008/R009 were used in their development.

    python training/runs/beamfan/eval_1217.py --data "DATA_DIR" [--hybrid DIR_WITH_R00x_hybrid.jsonl] [--out report.json]
"""
import argparse
import glob
import json
import os
from pathlib import Path
import sys

from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tools")]
import array_layout  # noqa: E402
import beamfan  # noqa: E402
from beam_background import background_from  # noqa: E402
from pkt_hops import hops  # noqa: E402

RECS = [("R001", "background (held-out part)", None), ("R002", "hexa 20 m, 2 m high", 0.0),
        ("R003", "hexa 50 m, 2 m high", 0.0), ("R004", "hexa 100 m, 10 m high", 0.0),
        ("R005", "hexa 150 m, 10 m high", 0.0), ("R008", "hexa 200 m, 5 m high", 0.0),
        ("R009", "hexa 200 m, 10 m high", 0.0)]
CAL_END = 33.0


def run(folder, layout, background, start=0.0, gains_path="-", hybrid=None, mvdr=True):
    """Beam fan over a recording. `hybrid` maps t_s -> Hybrid drone_present for the decision rule."""
    fan = beamfan.BeamDetector.create(layout, 30.0, background_path="-", gains_path=gains_path, use_mvdr=False).fan
    det = beamfan.BeamDetector(fan, layout, background=background, use_mvdr=mvdr)
    decision = beamfan.BeamDecision()
    trial = beamfan.BeamDecision(min_elevation=10.0)      # optional elevated-track alarms, for comparison
    rows = []
    for t, blocks in hops(folder, start):
        r = det.update(blocks, t)
        r["t_s"] = t
        r["hybrid"] = None if hybrid is None else hybrid.get(round(t, 1))
        r["beam_decision"], r["beam_support"] = decision.update(r, t, bool(r["hybrid"]))
        r["trial_decision"], r["trial_support"] = trial.update(r, t, bool(r["hybrid"]))
        rows.append(r)
    return rows


def summarise(rows, expect):
    """Detection rate of the Beam decision, how it was reached, and bearing quality on rows with a track."""
    ready = [r for r in rows if r["beam_status"] == "READY" and len(rows) and r["t_s"] - rows[0]["t_s"] >= 7.5]
    det = [r for r in ready if r["beam_decision"]]
    tracked = [r for r in ready if r["beam_present"]]
    out = dict(updates=len(ready), detected_pct=round(100 * len(det) / max(1, len(ready)), 1),
               track_pct=round(100 * len(tracked) / max(1, len(ready)), 1),
               first_s=round(det[0]["t_s"] - rows[0]["t_s"] + 0.5, 1) if det else None,
               median_ms=round(float(np.median([r["beam_ms"] for r in rows])), 1))
    out["support"] = dict(sorted(Counter(r["beam_support"] for r in det).items()))
    out["beam_only"] = sum(r["beam_decision"] and not r["hybrid"] for r in ready)
    trial = [r for r in ready if r["trial_support"] == "elevated track"]
    out["elevated_alarms_if_enabled"] = len(trial)
    out["elevated_by_plate"] = {p: sum(r["beam_plate"] == p for r in trial) for p in beamfan.BOARDS}
    if tracked:
        az = np.asarray([r["beam_azimuth_deg"] for r in tracked])
        out["median_bearing_deg"] = round(float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(az)))))) % 360, 1)
        out["plates"] = {p: sum(r["beam_plate"] == p for r in tracked) for p in beamfan.BOARDS}
        out["tracks_per_update"] = round(float(np.mean([len(r["beam_tracks"]) for r in tracked])), 2)
        if expect is not None:
            err = np.abs((az - expect + 180) % 360 - 180)
            out["bearing_within_20deg_pct"] = round(100 * float((err <= 20).mean()), 1)
            near = [any(abs((t["azimuth_deg"] - expect + 180) % 360 - 180) <= 20 for t in r["beam_tracks"]) for r in tracked]
            out["any_track_within_20deg_pct"] = round(100 * float(np.mean(near)), 1)
    return out


def hybrid_rows(path):
    if not path or not os.path.exists(path):
        return None
    return {round(r["t_s"], 1): r["drone_present"] for r in map(json.loads, open(path))}


def hybrid_pct(h, start):
    if h is None:
        return None
    usable = [v for t, v in h.items() if v is not None and t > start + 7.5]
    return round(100 * sum(bool(v) for v in usable) / max(1, len(usable)), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder holding the R0xx_* session folders")
    ap.add_argument("--hybrid", help="folder with R0xx_hybrid.jsonl worker replays (optional)")
    ap.add_argument("--gains", default="-", help="mic_gains.json to apply (default: none)")
    ap.add_argument("--beamformer", choices=("das", "mvdr"), default="das",
                    help="background-covariance MVDR (app default) or delay-and-sum beams")
    ap.add_argument("--out")
    args = ap.parse_args()
    layout = array_layout.field_stand_1217()
    folder = {r: glob.glob(os.path.join(args.data, r + "_*"))[0] for r, _, _ in RECS}
    mvdr = args.beamformer == "mvdr"
    background, n, weights = background_from(folder["R001"], layout, 30.0, 0.0, CAL_END, gains_path=args.gains, mvdr=mvdr)
    if weights:
        background["mvdr_weights"] = weights
    print(f"Site background: R001 0-{CAL_END:g} s ({n} windows), {args.beamformer.upper()} beams. "
          f"Layout: 17 Dec field stand (C9 faces the markers).")
    report = {}
    for rec, label, expect in RECS:
        start = CAL_END if rec == "R001" else 0.0
        h = hybrid_rows(os.path.join(args.hybrid, f"{rec}_hybrid.jsonl") if args.hybrid else None)
        s = summarise(run(folder[rec], layout, background, start, args.gains, h, mvdr), expect)
        s["hybrid_detected_pct"] = hybrid_pct(h, start)
        report[rec] = dict(label=label, **s)
        hy = "" if s["hybrid_detected_pct"] is None else f" | Hybrid {s['hybrid_detected_pct']:5.1f}%"
        bearing = (f" | bearing {s.get('median_bearing_deg')}°, {s.get('bearing_within_20deg_pct', '-')}% within 20°"
                   f" (any track {s.get('any_track_within_20deg_pct', '-')}%)"
                   if s.get("median_bearing_deg") is not None else "")
        print(f"{rec} {label:<28} Beam {s['detected_pct']:5.1f}% (tracks {s['track_pct']:5.1f}%, beam-only {s['beam_only']}) "
              f"of {s['updates']:3d}{hy}"
              f" | first {s['first_s']} s{bearing} | {s['median_ms']} ms")
        if s["support"] and any(s["support"].values()):
            print(f"     decided by: {s['support']}; primary track plates {s.get('plates')}; "
                  f"{s.get('tracks_per_update')} tracks per update; elevated-track alarms if enabled "
                  f"{s['elevated_alarms_if_enabled']} {s['elevated_by_plate']}")
    print("Caveats: one 33 s background, so false-alarm rates are not measured. R001 0-30 s trained Hybrid/Field; "
          "R004/R008/R009 were used in their development. Marker distances were planned, not measured.")
    if args.out:
        Path(args.out).write_text(json.dumps(dict(background=background["source"], results=report), indent=1))


if __name__ == "__main__":
    main()
