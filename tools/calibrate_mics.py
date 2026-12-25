"""Per-microphone gain balancing from a drone-free background recording.

Each microphone's level in the beam band (1.5-6.5 kHz) is compared with its plate's median level.
The correction brings every microphone to the median, limited to x0.25..x4 (+-12 dB). Microphones
that need more than +-6 dB are listed: check them for dirt, damage or a blocked port.

The result goes to app/settings/mic_gains.json, which the beam fan reads at start. Use a recording
without drones or nearby loud sources, so that every microphone hears the same sound field.

    python tools/calibrate_mics.py "DATA/R001_125918_NONE_still_nomarker_hx" --start 0 --end 30
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import signal

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import beamfan  # noqa: E402
from pkt_hops import BOARDS, plate_audio  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="folder with A8.pkt, B2.pkt, C9.pkt (no drone)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=30.0)
    ap.add_argument("--out", default=str(beamfan.GAINS_FILE))
    args = ap.parse_args()
    sos = signal.butter(6, beamfan.BAND, "bandpass", fs=beamfan.FS, output="sos")
    gains, report = {}, {}
    for b in BOARDS:
        x = plate_audio(args.session, b, args.start, args.end).astype(np.float32)
        if len(x) < beamfan.FS * 5:
            print(f"{b}: less than 5 s of audio, skipped")
            continue
        y = signal.sosfilt(sos, x - x.mean(0), axis=0)[beamfan.FS // 2:]
        rms = np.sqrt((y ** 2).mean(0))
        g = np.clip(np.median(rms) / np.maximum(rms, 1e-9), 0.25, 4.0)
        db = 20 * np.log10(g)
        odd = [int(i + 1) for i in np.where(np.abs(db) > 6)[0]]
        before = 20 * np.log10(np.percentile(rms, 90) / np.percentile(rms, 10))
        after = 20 * np.log10(np.percentile(rms * g, 90) / np.percentile(rms * g, 10))
        gains[b] = [round(float(v), 4) for v in g]
        report[b] = dict(spread_before_db=round(float(before), 2), spread_after_db=round(float(after), 2), check_mics=odd)
        print(f"{b}: level spread p10-p90 {before:.1f} dB -> {after:.1f} dB. Mics needing more than 6 dB: {odd or 'none'}")
    if not gains:
        sys.exit("No plate had enough audio.")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(version=1, band=list(beamfan.BAND), source=str(args.session),
                                   segment_s=[args.start, args.end], created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                                   report=report, gains=gains), indent=1), encoding="utf-8")
    print("Saved", out)


if __name__ == "__main__":
    main()
