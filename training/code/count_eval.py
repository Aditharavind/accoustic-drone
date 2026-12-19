"""Evaluate multi-drone counting on simulated mixtures of real recordings.

Sound adds linearly, so summing windows from different recordings simulates
several drones at once (no aerodynamic interaction, which is a stated limitation).
Cases: 0 drones (background), 1 drone, 2 drones (two different real drones,
or a real drone + another real drone at a different RPM), 3 drones.
python count_eval.py --cache CACHE --out reports/counting.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skyear import augment as A  # noqa: E402
from skyear.features import FeatureExtractor  # noqa: E402
from skyear.harmonic import extract_combs, group_combs  # noqa: E402

FS = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--win_s", type=float, default=2.0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    idx = json.load(open(os.path.join(a.cache, "index.json")))
    win = int(a.win_s * FS)
    from skyear.features import WIDE
    fe = FeatureExtractor(**WIDE).to(dev)  # market-wide f0 range for counting

    def pool(pred):
        out = []
        for e in idx:
            if e["role"] == "main" and pred(e):
                for arr in e["arrays"]:
                    p = os.path.join(a.cache, e["id"], f"{arr}.npy")
                    if os.path.exists(p):
                        out.append(np.load(p, mmap_mode="r"))
        return out

    bg = pool(lambda e: e["label"] == "background")
    ch = pool(lambda e: e["model"] == "chinese")
    ph = pool(lambda e: e["model"] == "phantom")

    def draw(src, n, length=win):
        o = []
        for _ in range(n):
            x = src[rng.integers(len(src))]
            s = rng.integers(0, x.shape[0] - length)
            o.append(np.asarray(x[s:s + length], np.float32).T)
        return torch.from_numpy(np.stack(o)).to(dev)

    def shifted(src, n, lo, hi):
        x = draw(src, n, int(win * 1.4))
        f = torch.from_numpy(rng.uniform(lo, hi, n).astype(np.float32)).to(dev)
        return A.rpm_shift(x, f, win)

    n = a.n
    cases = {
        "0_background": (0, draw(bg, n)),
        "1_chinese": (1, draw(ch, n) + draw(bg, n)),
        "1_phantom": (1, draw(ph, n) + draw(bg, n)),
        "2_chinese+phantom (similar f0, expected hard)": (2, draw(ch, n) + draw(ph, n) + draw(bg, n)),
        "2_drone+drone_at_1.3x_rpm": (2, draw(ph, n) + shifted(ch, n, 1.25, 1.4) + draw(bg, n)),
        "3_drone+1.3x+0.75x": (3, draw(ph, n) + shifted(ch, n, 1.25, 1.4) + shifted(ch, n, 0.7, 0.8) + draw(bg, n)),
    }
    with torch.no_grad():
        W_bg = fe(cases["0_background"][1])[0][:, 0].mean(-1).cpu().numpy() * 10
    # threshold: 99th percentile of the strongest comb score on background (CFAR-style)
    s0 = [extract_combs(w, fe.f0_grid.cpu().numpy(), fe.bin_hz, fe.b0, thr_db=0.0, max_combs=1) for w in W_bg]
    thr = float(np.quantile([c[0]["score_db"] if c else 0 for c in s0], 0.99))
    res = dict(threshold_db=thr, cases={})
    for name, (truth, X) in cases.items():
        with torch.no_grad():
            W = fe(X)[0][:, 0].mean(-1).cpu().numpy() * 10
        counts = [len(group_combs(extract_combs(w, fe.f0_grid.cpu().numpy(), fe.bin_hz, fe.b0, thr_db=thr)))
                  for w in W]
        counts = np.array(counts)
        res["cases"][name] = dict(truth=truth, exact=float((counts == truth).mean()),
                                  hist={int(k): int(v) for k, v in zip(*np.unique(counts, return_counts=True))})
        print(name, res["cases"][name], flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
