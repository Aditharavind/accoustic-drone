"""Synthetic off-axis check for the SkyEar 8 Beam preset on the 17 Dec 2026 stand.

The R002 hexa sound (20 m, C9's 128-microphone mean) is re-radiated as a plane wave from 0, 30 and 60
degrees (C9 faces 0, B2 120, A8 240) at 5 degrees elevation, scaled by -14 and -20 dB (about 100 m and
200 m by spherical spreading) and mixed into the R001 background after 33 s (not used by the site
background). Board shadowing: 0 dB within 75 degrees of a plate's normal, -13 dB from behind (the
measured lower bound on 17 Dec), linear in between.

Each case is written as A8/B2/C9.pkt and replayed through the real worker (Session) with the Beam
preset, so the same run logs Hybrid (hybrid_decision) and the beam tracks.

    python training/runs/beamfan/offaxis_synthetic.py --data "DATA_DIR" --work "SCRATCH_DIR" --background bg.json

Build the background first:
    python tools/beam_background.py "DATA_DIR/R001_..." --layout field1217 --end 33 --out bg.json
"""
import argparse
from collections import Counter
import glob
import json
import os
from pathlib import Path
import sys

import numpy as np

APP = Path(__file__).resolve().parents[3] / "app"
sys.path[:0] = [str(APP), str(APP / "code")]
import array_layout  # noqa: E402
import beamfan  # noqa: E402
from pkt_hops import plate_audio  # noqa: E402
from skyear.pkt import REC  # noqa: E402
from sound_direction import array_geometry  # noqa: E402

FIRST_HOP = 66            # 33 s into R001
SHADOW_DB = 13.0


def build(r001, src, layout, az, level, out):
    pos, speed = array_geometry(30.0, layout)
    maps = {b: np.memmap(os.path.join(r001, b + ".pkt"), REC, "r") for b in beamfan.BOARDS}
    first = FIRST_HOP * 2000
    n = min(len(m) for m in maps.values()) - first
    n -= n % 2000
    T = n * 4
    s = src[:T]
    S = np.fft.rfft(np.pad(s, (0, 4096)))
    f = np.fft.rfftfreq(len(s) + 4096, 1 / 16000)
    a, e = np.radians([az, 5.0])
    u = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    g = 10 ** (level / 20)
    os.makedirs(out, exist_ok=True)
    for b in beamfan.BOARDS:
        rec = np.array(maps[b][first:first + n])
        audio = rec["p"][:, 16:].copy().view("<i2").reshape(T, 128).astype(np.float32)
        lead = pos[b] @ u / speed
        cn = float(u @ beamfan.plate_normal(pos[b], beamfan.unit(layout[b]["yaw_deg"], layout[b]["tilt_deg"])))
        shade = 10 ** (-SHADOW_DB * np.clip((0.26 - cn) / 0.52, 0, 1) / 20)
        for m in range(128):
            audio[:, m] += shade * g * np.fft.irfft(S * np.exp(2j * np.pi * f * lead[m]), len(s) + 4096)[:T]
        rec["p"][:, 16:] = np.clip(audio, -32000, 32000).astype("<i2").view("u1").reshape(n, -1)
        rec["t"] = np.arange(n) / 4000.0
        rec.tofile(os.path.join(out, b + ".pkt"))


def score(rows, az):
    ready = [r for r in rows if r.get("beam_status") == "READY" and r["t_s"] >= 8.0]
    trk = [r for r in ready if r.get("beam_track")]
    near = [any(abs((t["azimuth_deg"] - az + 180) % 360 - 180) <= 20 for t in r["beam_tracks"]) for r in trk]
    pct = lambda k: round(100 * k / max(1, len(ready)), 1)
    return dict(updates=len(ready), beam_pct=pct(sum(bool(r["drone_present"]) for r in ready)),
                hybrid_pct=pct(sum(bool(r["hybrid_decision"]) for r in ready)), track_pct=pct(len(trk)),
                any_track_within_20deg_pct=round(100 * float(np.mean(near)), 1) if near else None,
                primary_plates=dict(Counter(r["beam_plate"] for r in trk)),
                support=dict(Counter(r.get("beam_support") for r in ready if r["drone_present"])),
                beam_ms_max=max(r.get("beam_ms") or 0 for r in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True, help="folder for the synthetic recordings and logs")
    ap.add_argument("--background", required=True, help="beam background built from R001 0-33 s, field1217 layout")
    args = ap.parse_args()
    r001 = glob.glob(os.path.join(args.data, "R001_*"))[0]
    r002 = glob.glob(os.path.join(args.data, "R002_*"))[0]
    layout = array_layout.field_stand_1217()
    src = plate_audio(r002, "C9", 0, 40).astype(np.float64).mean(1)
    src -= src.mean()
    os.chdir(APP)
    import presence_client as pc
    array_layout.load = lambda: layout          # replay with the 17 Dec stand without touching saved settings
    os.environ["SKYEAR_BEAM_BACKGROUND"] = os.path.abspath(args.background)
    results = {}
    for az in (0, 30, 60):
        for level in (-14, -20):
            name = f"az{az}_l{-level}"
            folder = os.path.join(args.work, name)
            if not os.path.exists(os.path.join(folder, "C9.pkt")):
                build(r001, src, layout, az, level, folder)
            rows = list(pc.Session(pc.SERVER, list(beamfan.BOARDS), folder=folder, temperature=30., preset=pc.BEAM).rows())
            with open(os.path.join(args.work, name + ".jsonl"), "w") as fh:
                for r in rows:
                    fh.write(json.dumps(r, default=str) + "\n")
            results[name] = score(rows, az)
            print(name, results[name], flush=True)
    Path(args.work, "offaxis.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
