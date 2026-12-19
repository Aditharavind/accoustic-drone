"""Sim-to-real parity check (CONTEXT.md section 11 A): compare physics features of REAL recordings
(Chinese drone, Phantom, background) with synthetic drones rendered by skyear.synth + real background.

  python parity_check.py --cache features/cache [--feat wide] [--n 300]
Pass criteria: synth coh_1000_2000 / coh_2000_4000 inside the real drone range, tonal_sum_2000_4000 >
tonal_mic_2000_4000, peaks_2000_4000 > 0, and f0 on real drones near the true BPF (~262-276 Hz).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402
from skyear import augment as A  # noqa: E402
from skyear.data import make_split  # noqa: E402
from skyear.features import WIDE, WIDE_V3, FeatureExtractor  # noqa: E402
from skyear.synth import SynthBank  # noqa: E402
import tree_head as TH  # noqa: E402

FS = 16000
SHOW = ["comb_top1_db", "f0_hz", "coh_200_500", "coh_1000_2000", "coh_2000_4000", "tonal_sum_2000_4000",
        "tonal_mic_2000_4000", "peaks_1000_2000", "peaks_2000_4000"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--feat", default="v4", choices=["v3", "v4"])
    a = ap.parse_args()
    np.random.seed(0)
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kw = WIDE if a.feat == "v4" else WIDE_V3
    fe = FeatureExtractor(**kw).to(dev).eval()
    bands = TH.bands_for(kw)
    names = TH.names_for(bands)
    index = json.load(open(os.path.join(a.cache, "index.json")))
    sp = make_split(index, "all")
    data = T.load_sessions(sp["train"], a.cache, "cpu")
    win = 2 * FS
    groups = {}
    for lab, mdl in (("drone", "chinese"), ("drone", "phantom"), ("background", None)):
        ids = {e["id"] for e in sp["train"] if e["label"] == lab and (mdl is None or e.get("model") == mdl)}
        W = torch.cat([T.windows(v, win, FS)[1] for k, v in data.items() if k[0] in ids])
        groups[f"real_{mdl or 'bg'}"] = W[torch.randperm(len(W))[:a.n]]
    neg = T.Sampler(data, sp["train"], "background", dev)
    bank = SynthBank(a.n, int(win * 1.3), device=dev, seed=3)
    s = bank.draw(a.n, win)
    b = neg.draw(a.n, win)
    groups[f"synth+bg@{a.snr:+.0f}dB"] = (b + s * (A.rms(b) * 10 ** (a.snr / 20))[:, None, None]).cpu()
    out = {}
    print(f"{'group':18s} " + " ".join(f"{n[:19]:>19s}" for n in SHOW))
    for g, X in groups.items():
        F_ = torch.cat([TH.handcrafted(fe, X[i:i + 64].to(dev), bands).cpu() for i in range(0, len(X), 64)]).numpy()
        med = {n: float(np.median(F_[:, names.index(n)])) for n in SHOW if n in names}
        if g.startswith("real_") and g != "real_bg":
            f0 = F_[:, names.index("f0_hz")]
            med["f0_near_bpf_frac"] = float(np.mean((f0 > 245) & (f0 < 295)))
        out[g] = med
        print(f"{g:18s} " + " ".join(f"{med.get(n, float('nan')):19.2f}" for n in SHOW)
              + (f"   f0 in 245-295 Hz: {med['f0_near_bpf_frac']:.2f}" if "f0_near_bpf_frac" in med else ""))
    json.dump(out, open("/tmp/parity.json", "w"), indent=1)
