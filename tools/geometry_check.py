"""Estimate the microphone-layout scale of each plate from background noise.

The plate coordinates are the vendor's LS9216 layout multiplied by a scale. Two values exist in the
project: x2.863 (jetson/mic_geometry_LS8026F.csv, fitted to noise) and x3.00 (jetson/calibration.json,
measured with a ruler, used by the app). In a diffuse sound field the coherence between two mics
depends only on their distance d: Re(coherence) = sin(kd)/(kd). This tool compares the measured
coherence of all 8128 mic pairs with that model for a range of scales and reports the best fit.

Outdoor sound is not perfectly diffuse (wind, a generator, the ground), so treat the answer as a
check, not a calibration. A ruler measurement of the board is the final word. This tool changes no file.

    python tools/geometry_check.py "DATA/R001_125918_NONE_still_nomarker_hx" --start 0 --end 30
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy import signal

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
from pkt_hops import BOARDS, plate_audio  # noqa: E402


def base_layout():
    rows = []
    with open(APP / "jetson" / "mic_geometry_LS8026F.csv", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or line.startswith("ch,"):
                continue
            r = next(csv.reader([line]))
            rows.append((float(r[4]), float(r[5])))
    return np.asarray(rows) / 1000.0          # LS9216 coordinates in metres, scale 1


def coherence(x, nper=1024, fmin=400.0, fmax=3000.0):
    f, t, Z = signal.stft(x.T, 16000, nperseg=nper)            # [128, F, T]
    keep = (f >= fmin) & (f <= fmax)
    Z = Z[:, keep, :]
    S = np.einsum("aft,bft->fab", Z, np.conj(Z)) / Z.shape[-1]
    d = np.sqrt(np.real(np.einsum("faa->fa", S)))
    G = S / (d[:, :, None] * d[:, None, :] + 1e-20)
    # Drop strongly tonal bins (a generator line is directional, not diffuse).
    iu = np.triu_indices(128, 1)
    mag = np.abs(G[:, iu[0], iu[1]]).mean(1)
    ok = mag < np.percentile(mag, 80)
    return f[keep][ok], np.real(G[ok][:, iu[0], iu[1]]), iu


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=30.0)
    ap.add_argument("--speed", type=float, default=349.0, help="speed of sound, m/s")
    args = ap.parse_args()
    base = base_layout()
    scales = np.round(np.arange(2.60, 3.201, 0.01), 3)
    for b in BOARDS:
        x = plate_audio(args.session, b, args.start, args.end).astype(np.float32)
        if len(x) < 16000 * 5:
            print(f"{b}: not enough audio")
            continue
        f, re, iu = coherence(x - x.mean(0))
        d0 = np.linalg.norm(base[iu[0]] - base[iu[1]], axis=1)
        score = []
        for s in scales:
            kd = 2 * np.pi * f[:, None] * (s * d0)[None, :] / args.speed
            model = np.sinc(kd / np.pi)
            score.append(np.corrcoef(model.ravel(), re.ravel())[0, 1])
        score = np.asarray(score)
        best = scales[int(np.argmax(score))]
        at = {s: score[np.argmin(np.abs(scales - s))] for s in (2.863, 3.0)}
        verdict = ""
        if best in (scales[0], scales[-1]) or score.max() < 0.8:
            verdict = "  -> INCONCLUSIVE: the sound field in this recording is not diffuse enough."
        print(f"{b}: best scale x{best:.2f} (fit r={score.max():.3f}); r at x2.863 = {at[2.863]:.3f}, "
              f"at x3.00 = {at[3.0]:.3f}{verdict}")
    print("Measure the board with a ruler before changing jetson/calibration.json.")


if __name__ == "__main__":
    main()
