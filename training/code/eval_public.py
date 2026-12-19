"""Unseen REAL drones test: public recordings of drone models that are NOT in our data
(DroneNoise DB, Salford, CC BY 4.0: DJI Mini 3 Pro '3p', DJI Matrice 300 'M3', Yuneec H520E hexa 'Yn',
'Fp' unidentified; + companion set). Each mono recording is resampled to 16 kHz, rendered as a
plane wave on the 9-channel array input and mixed into OUR real test-site background (date-disjoint
from every training drone) at fixed per-mic SNRs. Negatives = other windows of that background.
Reports AUC, Pd at 1 % / 0.1 % FPR per drone model and SNR, for CNN ensemble, tree, fusion and physics.

  python eval_public.py --cache features/cache --public data_public --model a.pt [b.pt ..] --tree t.pkl --out r.json
Note: public clips are high-passed at 30 Hz (their energy is >95 % sub-20 Hz wind rumble); they still carry
in-band site/wind noise of their own, so the true drone SNR is somewhat below nominal (conservative).
"""
import argparse
import glob
import json
import os
import pickle
import re
import sys
from collections import defaultdict

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skyear import augment as A  # noqa: E402
from skyear.data import make_split  # noqa: E402
from skyear.features import FeatureExtractor, physics_score  # noqa: E402
from skyear.model import DroneNet  # noqa: E402
from skyear.synth import REALISM, render_array  # noqa: E402

NEAR = dict(REALISM, alt_m=(0.5, 5.0))  # recordings are used 'as is' (~5 m): elevation 6-90 deg
from train import auc, load_sessions, pd_at_fpr, windows  # noqa: E402

FS = 16000
NAMES = {"3p": "DJI Mini 3 Pro (quad, 249 g)", "M3": "DJI Matrice 300 RTK (quad, ~6 kg)",
         "Yn": "Yuneec H520E (hexa, ~1.6 kg)", "Fp": "DroneNoise 'Fp' (unidentified)",
         "X1": "companion 'X1' (likely XAG P40 agri), hover", "X4": "companion 'X4' (likely XAG agri), flyover"}


def load_wav(p):
    sr, x = wavfile.read(p)
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x[:, 0]
    from math import gcd
    g = gcd(int(sr), FS)
    y = resample_poly(x, FS // g, int(sr) // g)
    # ground-plate mics: >95 % of the energy is <20 Hz wind/infrasound, outside our band (and our MEMS
    # arrays' response). High-pass so that the nominal SNR refers to in-band (>=30 Hz) drone sound.
    return sosfiltfilt(butter(4, 30.0, "highpass", fs=FS, output="sos"), y).astype(np.float32)


def collect(public):
    """drone code -> list of mono clips (one per event, mic M1 or the single recorded channel)."""
    clips = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(public, "**", "*.wav"), recursive=True)):
        b = os.path.basename(p)
        if b.startswith("Calib") or re.search(r"_(Aur|HBroadBand|HTonal|H_Aur)", b):
            continue  # calibration tones and auralisations (synthetic) are not real recordings
        m = re.match(r"(?:Ed_)?([A-Za-z0-9]+?)_", b)
        mic = re.search(r"_M(\d+)\.wav$", b)
        if not m or (mic and mic.group(1) != "1"):
            continue
        code = m.group(1) + ("_hover" if "_H_" in b and m.group(1) in ("3p", "M3", "Yn") else "")
        clips[code].append(load_wav(p))
    return clips


_BAND = butter(4, [100.0, 5000.0], "bandpass", fs=FS, output="sos")


def drone_windows(x, win, hop, keep=0.4):
    """Windows where the 100-5000 Hz (rotor) band is loudest: drone nearest the mics, not wind gusts."""
    xb = sosfiltfilt(_BAND, x)
    s = np.arange(0, len(x) - win + 1, hop)
    e = np.array([np.mean(xb[i:i + win] ** 2) for i in s])
    sel = s[e >= np.quantile(e, 1 - keep)]
    return np.stack([x[i:i + win] for i in sel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--public", required=True)
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--tree", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", default="synth_to_real", help="its test background is used")
    ap.add_argument("--snr", default="10,0,-10,-15,-20")
    ap.add_argument("--confusers", default=None, help="noise bank .npz: false alarms on held-out ESC-50 fold 5")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    np.random.seed(0)
    models = []
    for path in a.model:
        ck = torch.load(path, map_location=dev)
        m = DroneNet(feat_kw=ck.get("feat_kw"), width=ck.get("width", 32)).to(dev).eval()
        m.load_state_dict(ck["model"])
        models.append(m)
    tree = None
    if a.tree and os.path.exists(a.tree):
        from tree_head import TreeModel
        tk = pickle.load(open(a.tree, "rb"))
        tree = TreeModel(tk["clf"], FeatureExtractor(**tk.get("feat_kw", {})).to(dev), tk.get("bands")).eval()
    win, hop = 2 * FS, FS // 2
    index = json.load(open(os.path.join(a.cache, "index.json")))
    split = make_split(index, a.fold)
    bg = [e for e in split["test"] if e["label"] == "background"]
    data = load_sessions(bg, a.cache, "cpu")
    B = torch.cat([windows(x, win, hop)[1] for x in data.values()])
    B = B[torch.randperm(len(B))]
    half = len(B) // 2
    Bneg, Bmix = B[:half], B[half:]

    @torch.no_grad()
    def run(X, bs=128):
        out = defaultdict(list)
        for i in range(0, len(X), bs):
            x = X[i:i + bs].to(dev)
            ls, ph = [], None
            for m in models:
                lg, harm = m(x, return_feats=True)
                ls.append(lg.float())
                ph = physics_score(harm).float() if ph is None else ph
            cnn = torch.stack(ls).mean(0)
            out["cnn"].append(cnn.cpu())
            out["physics"].append(ph.cpu())
            if tree is not None:
                t = tree(x).float()
                out["tree"].append(t.cpu())
                out["fused"].append(((cnn + t) / 2).cpu())
        return {k: torch.cat(v).numpy() for k, v in out.items()}

    neg = run(Bneg)
    res = dict(bg_windows=len(Bneg), bg_sessions=[e["id"] for e in bg], models=a.model, tree=a.tree, drones={})
    clips = collect(a.public)
    print("public drones:", {k: len(v) for k, v in clips.items()}, flush=True)
    for code, cl in clips.items():
        W = np.concatenate([drone_windows(c, win, hop) for c in cl if len(c) >= win])
        W = torch.from_numpy(W[np.random.permutation(len(W))[:600]])
        r = dict(name=NAMES.get(code.replace("_hover", ""), code) + (" [hover]" if code.endswith("_hover") else ""), events=len(cl), windows=len(W), snr={})
        for snr in [float(s) for s in a.snr.split(",")]:
            S = torch.cat([render_array(W[i:i + 128].to(dev), max_dist_m=5.01, realism=NEAR).cpu()
                           for i in range(0, len(W), 128)])
            b = Bmix[torch.randint(0, len(Bmix), (len(S),))]
            X = b + S * (A.rms(b) * 10 ** (snr / 20))[:, None, None]
            pos = run(X)
            r["snr"][f"{snr:+.0f}dB"] = {k: dict(auc=round(auc(pos[k], neg[k]), 4),
                                                   pd_at_fpr1pct=round(pd_at_fpr(pos[k], neg[k], 0.01)[0], 4),
                                                   pd_at_fpr0_1pct=round(pd_at_fpr(pos[k], neg[k], 0.001)[0], 4))
                                          for k in pos}
            print(code, f"{snr:+.0f}dB", {k: v["pd_at_fpr1pct"] for k, v in r["snr"][f"{snr:+.0f}dB"].items()}, flush=True)
        res["drones"][code] = r
    if a.confusers:
        from skyear.noise import NoiseBank
        nb = NoiseBank(a.confusers, device=dev, train=False)
        res["confusers"] = {}
        thr = {k: float(np.quantile(v, 0.99)) for k, v in neg.items()}
        for lvl in (0.0, 10.0):
            per = defaultdict(lambda: defaultdict(list))
            for c in sorted(set(nb.cats)):
                idx = np.nonzero(nb.cats == c)[0]
                sel = torch.from_numpy(np.repeat(idx, 6))
                x = torch.cat([nb.draw_idx(sel[i:i + 128].numpy(), win).cpu() for i in range(0, len(sel), 128)])
                b = Bmix[torch.randint(0, len(Bmix), (len(x),))]
                X = b + x * (A.rms(b) * 10 ** (lvl / 20))[:, None, None]
                sc = run(X)
                for k in sc:
                    per[k][c] = float((sc[k] > thr[k]).mean())
            res["confusers"][f"{lvl:+.0f}dB"] = {k: dict(v) for k, v in per.items()}
            for k in per:
                worst = sorted(per[k].items(), key=lambda t: -t[1])[:6]
                print(f"confusers {lvl:+.0f}dB {k}: mean FA {np.mean(list(per[k].values())):.3f}, worst {worst}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
