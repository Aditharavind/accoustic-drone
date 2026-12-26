"""Save a site background for the SkyEar 8 Beam preset from a drone-free recording.

Every beam's 8 s coherence is computed over the segment and its median becomes that beam's
background. With a saved background the beam fan starts ready instead of spending its first minute
learning. Record it at the deployment site with the stand in its final position, no drone flying,
and the usual site noise (generator, road) present. The layout must match the one used live.

Beams are delay-and-sum unless --mvdr is given (or SKYEAR_BEAM_MVDR=1 is set), matching the app. An
MVDR background only works in the app with SKYEAR_BEAM_MVDR=1, and a delay-and-sum one only without it.

    python tools/beam_background.py "DATA/R001_125918_NONE_still_nomarker_hx" --layout field1217 --end 33
"""
import argparse
from pathlib import Path
import sys

import numpy as np

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import array_layout  # noqa: E402
import beamfan  # noqa: E402
from pkt_hops import hops  # noqa: E402


def pick_layout(name):
    if name == "factory":
        return array_layout.factory()
    if name == "field1217":
        return array_layout.field_stand_1217()
    if name == "saved":
        return array_layout.load()
    raise SystemExit("layout must be factory, field1217 or saved")


def background_from(session, layout, temperature=30.0, start=0.0, end=None, gains_path=beamfan.GAINS_FILE,
                    mvdr=None, diag_load=beamfan.MVDR_DIAG_LOAD):
    mvdr = beamfan.mvdr_from_env() if mvdr is None else bool(mvdr)
    det = beamfan.BeamDetector.create(layout, temperature, background_path="-", gains_path=gains_path,
                                      learn_s=0.0, use_mvdr=mvdr, diag_load=diag_load)
    if mvdr:
        cov_sums = {n: None for n in beamfan.BOARDS}
        cov_counts = {n: 0 for n in beamfan.BOARDS}
        for _, blocks in hops(session, start, end):
            for name in beamfan.BOARDS:
                blk = blocks.get(name)
                if blk is None or len(blk) < beamfan.NFFT:
                    continue
                _, _, _, cov, nf = det.fan.measure(name, blk, return_cov=True)
                cov_sums[name] = cov if cov_sums[name] is None else (cov_sums[name] + cov)
                cov_counts[name] += nf
        det.fan.fit_mvdr(cov_sums, cov_counts, diag_load=diag_load)
    longs, shorts = [], []
    for t, blocks in hops(session, start, end):
        det.update(blocks, t)
        if len(det.hist) == beamfan.LONG_HOPS:
            longs.append(det._coherence(beamfan.LONG_HOPS))
            shorts.append(det._coherence(beamfan.SHORT_HOPS))
    if len(longs) < 4:
        raise SystemExit("Need at least 10 s of audio for a background.")
    longs, shorts = np.asarray(longs), np.asarray(shorts)
    det.base = np.nanmedian(longs, axis=0)
    # Each beam's variability: p95 above its median, never below 1 dB (8 s) / 1.5 dB (2 s).
    det.spread_long = np.maximum(np.nanpercentile(longs, 95, axis=0) - det.base, 1.0)
    det.spread_short = np.maximum(np.nanpercentile(shorts, 95, axis=0) - det.base, 1.5)
    if not np.isfinite(det.base).all():
        raise SystemExit("A plate had no usable audio in this segment.")
    data = det.background(f"{Path(session).name} {start:g}-{end if end is not None else 'end'} s")
    return data, len(longs), det.fan.export_mvdr_weights()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--layout", default="saved", help="factory, field1217 or saved (default)")
    ap.add_argument("--temperature", type=float, default=30.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--mvdr", dest="mvdr", action="store_true", default=None,
                      help="fit background MVDR beams (the app then needs SKYEAR_BEAM_MVDR=1)")
    mode.add_argument("--no-mvdr", dest="mvdr", action="store_false", help="delay-and-sum beams")
    ap.add_argument("--out", default=str(beamfan.BACKGROUND_FILE))
    args = ap.parse_args()
    data, n, mvdr_w = background_from(args.session, pick_layout(args.layout), args.temperature, args.start, args.end,
                                      mvdr=args.mvdr)
    beamfan.save_background(args.out, data, mvdr_weights=mvdr_w)
    for name in beamfan.BOARDS:
        v = np.asarray(data["baseline_db"][name])
        sp = np.asarray(data["spread_long_db"][name])
        print(f"{name}: beam background median {np.median(v):.1f} dB, range {v.min():.1f} to {v.max():.1f} dB; "
              f"variability (p95 above median) {np.median(sp):.1f} dB, max {sp.max():.1f} dB")
    print(f"Saved {args.out} from {n} windows (MVDR={'on' if mvdr_w else 'off'})")


if __name__ == "__main__":
    main()
