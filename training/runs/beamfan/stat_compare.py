"""Compare two beam statistics on the 17 Dec 2026 recordings (and optionally the synthetic off-axis cases).

    python training/runs/beamfan/stat_compare.py --data "DATA_DIR" --cache "SCRATCH/statcache" [--synth "SCRATCH/synth"]


coherence: beam power / mean single-mic power (current). A loud source in any direction raises the
           denominator fully, because a single mic hears every direction.
contrast:  beam power / median beam power of the same plate. A loud source elsewhere enters the
           median only through sidelobes.
For each case: % of 8 s windows where a beam within 15 deg of the true bearing clears its threshold
(excess over its own background >= max(6 dB, p95 spread + 2 dB)), and % where any other beam does.
"""
import argparse
import glob
import os
from pathlib import Path
import sys

import numpy as np

APP = str(Path(__file__).resolve().parents[3] / "app")
sys.path[:0] = [APP, os.path.join(APP, "code")]
import array_layout  # noqa: E402
import beamfan  # noqa: E402
from pkt_hops import hops  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True, help="folder holding the R0xx_* session folders")
ap.add_argument("--synth", help="work folder of offaxis_synthetic.py (optional)")
ap.add_argument("--cache", required=True, help="folder for cached beam powers")
args = ap.parse_args()
D, CACHE = args.data, args.cache
lay = array_layout.field_stand_1217()
fan = beamfan.BeamDetector.create(lay, 30.0, background_path="-", gains_path="-").fan
os.makedirs(CACHE, exist_ok=True)


def powers(folder, start=0.0, end=None, tag=None):
    path = os.path.join(CACHE, (tag or os.path.basename(folder)) + ".npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["bp"], z["mp"]
    bp, mp = [], []
    for t, blocks in hops(folder, start, end):
        b, m = [], []
        for name in beamfan.BOARDS:
            a, _, c = fan.measure(name, blocks[name])
            b.append(a); m.append(c)
        bp.append(b); mp.append(m)
    bp, mp = np.asarray(bp), np.asarray(mp)
    np.savez(path, bp=bp, mp=mp)
    return bp, mp


def stat(bp, mp, kind, hops_n=16):
    k = np.ones(hops_n)
    sb = np.apply_along_axis(lambda x: np.convolve(x, k, "valid"), 0, bp)      # [W, 3, B]
    if kind == "coherence":
        sm = np.apply_along_axis(lambda x: np.convolve(x, k, "valid"), 0, mp)  # [W, 3]
        return 10 * np.log10(sb / sm[:, :, None])
    return 10 * np.log10(sb / np.median(sb, axis=2, keepdims=True))


dirs = np.array([[d for d in fan.plates[n]["dirs"]] for n in beamfan.BOARDS])   # [3, B, 2]
bg_bp, bg_mp = powers(glob.glob(os.path.join(D, "R001_*"))[0], 0, 33, "R001_bg")
ho_bp, ho_mp = powers(glob.glob(os.path.join(D, "R001_*"))[0], 33, None, "R001_heldout")
cases = [("R001 held-out", ho_bp, ho_mp, None)]
for rec in ("R002", "R003", "R004", "R005", "R008", "R009"):
    bp, mp = powers(glob.glob(os.path.join(D, rec + "_*"))[0])
    cases.append((rec, bp, mp, 0.0))
for name in sorted(os.listdir(args.synth)) if args.synth else []:
    if os.path.exists(os.path.join(args.synth, name, "C9.pkt")):
        bp, mp = powers(os.path.join(args.synth, name), tag="synth_" + name)
        cases.append(("synth " + name, bp, mp, float(name.split("_")[0][2:])))

for kind in ("coherence", "contrast"):
    bg = stat(bg_bp, bg_mp, kind)
    base = np.median(bg, 0)
    need = np.maximum(6.0, np.percentile(bg, 95, 0) - base + 2.0)
    print(f"== {kind}")
    for label, bp, mp, az in cases:
        margin = stat(bp, mp, kind) - base - need                                  # [W, 3, B]
        if az is None:
            target = np.zeros(base.shape, bool)
        else:
            target = np.abs(beamfan.wrap180(dirs[..., 0] - az)) <= 15
        tgt = (margin[:, target].max(1) >= 0).mean() * 100 if target.any() else float("nan")
        other = (margin[:, ~target].max(1) >= 0).mean() * 100
        best = np.median(margin[:, target].max(1)) if target.any() else float("nan")
        print(f"  {label:<16} target beams clear {tgt:5.1f}% (median margin {best:5.1f} dB) | other beams clear {other:5.1f}%")
