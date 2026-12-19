"""Drone SIZE class from the propeller signature (after detection).

Hover blade-pass frequency falls with propeller size (reports/Drone acoustic signatures by class.md):
  small     FPV / cinewhoop (3-5 in props)           BPF ~400-1500 Hz
  consumer  Mini / Mavic / Air / Phantom (6-10 in)    BPF ~150-380 Hz
  enterprise Matrice-class (15-22 in)                 BPF ~80-200 Hz
  large     agricultural / heavy-lift hexa-octo (30-54 in)  BPF ~25-95 Hz
  fixed_wing fixed-wing / VTOL pusher prop (+ engine firing tones)
Frequency alone is ambiguous (the comb found may be the shaft rate = BPF / blades), so the classifier
also sees the harmonic profile (strength of harmonics 1..10) and the comb evidence at f0 x {1/3, 1/2, 2, 3, 4}.

Trained ONLY on synthetic drones (skyear/synth.py, known class) mixed into real site background.
Tested on REAL drones of known type: our Phantom + Chinese drone (consumer) and public DroneNoise recordings
(Mini 3 Pro = consumer, Matrice 300 = enterprise, Yuneec H520E hexa = consumer, companion X1/X4 = large).

  python size_class.py --cache features/cache --public data_public --out runs/size_class [--noise bank.npz]
"""
import argparse
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402
from eval_public import collect, drone_windows  # noqa: E402
from skyear import augment as A  # noqa: E402
from skyear.data import make_split  # noqa: E402
from skyear.features import WIDE, FeatureExtractor  # noqa: E402
from skyear.synth import REALISM, render_array, synth_mono  # noqa: E402

NEAR = dict(REALISM, alt_m=(0.5, 5.0))
from tree_head import bands_for, handcrafted  # noqa: E402

FS = 16000
GROUP = {"fpv_racing": "small", "cinewhoop": "small", "mini_consumer": "consumer", "prosumer": "consumer",
         "enterprise": "enterprise", "large_hexa_agri": "large", "heavy_octo": "large",
         "fixed_wing_vtol": "fixed_wing"}
CLASSES = ["small", "consumer", "enterprise", "large", "fixed_wing"]
REAL_TRUTH = {"3p": "consumer", "3p_hover": "consumer", "M3": "enterprise", "M3_hover": "enterprise",
              "Yn": "consumer", "Yn_hover": "consumer", "X1": "large", "X4": "large"}


@torch.no_grad()
def size_features(fe, x):
    F_ = handcrafted(fe, x, bands_for(fe.kw))
    feats, harm = fe(x)
    Hm = harm.mean(-1)
    i1 = Hm.argmax(-1)
    grid = fe.f0_grid
    f0 = grid[i1]
    ex = []
    for m in (1 / 3, 1 / 2, 2.0, 3.0, 4.0):
        j = torch.searchsorted(grid, (f0 * m).clamp(grid[0], grid[-1]))
        j = j.clamp(0, len(grid) - 1)
        ok = ((f0 * m) >= grid[0]) & ((f0 * m) <= grid[-1])
        ex.append(torch.where(ok, Hm.gather(1, j[:, None]).squeeze(1), torch.zeros_like(f0)))
    W = feats[:, 0].mean(-1) * 10  # [B, F] whitened sum-beam spectrum, dB
    for k in range(1, 11):
        b = (torch.round(f0 * k / fe.bin_hz).long() - fe.b0).clamp(0, W.shape[1] - 1)
        ok = (f0 * k) < (fe.b1 * fe.bin_hz)
        ex.append(torch.where(ok, W.gather(1, b[:, None]).squeeze(1), torch.full_like(f0, -10.0)))
    ex.append(torch.log(f0))
    return torch.cat([F_, torch.stack(ex, 1)], 1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--public", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_train", type=int, default=24000)
    ap.add_argument("--noise", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    np.random.seed(0)
    fe = FeatureExtractor(**WIDE).to(dev).eval()
    index = json.load(open(os.path.join(a.cache, "index.json")))
    split = make_split(index, "all")
    data = T.load_sessions(split["train"], a.cache, "cpu")
    neg = T.Sampler(data, split["train"], "background", dev)
    noise = None
    if a.noise:
        from skyear.noise import NoiseBank
        noise = NoiseBank(a.noise, device=dev, train=True)
    win = 2 * FS
    Xs, ys = [], []
    t0 = time.time()
    for i in range(0, a.n_train, 256):
        m, md = synth_mono(256, win, device=dev, seed=1000 + i)
        s = render_array(m, max_dist_m=300.0)
        b = neg.draw(256, win)
        snr = torch.empty(256, device=dev).uniform_(-8.0, 15.0)  # detectable range: classify after detection
        x = b + s * (A.rms(b) * torch.pow(10.0, snr / 20))[:, None, None]
        if noise is not None:
            sel = torch.nonzero(torch.rand(256) < 0.4).flatten()
            if len(sel):
                e = noise.draw(len(sel), win)
                x[sel] = x[sel] + e * (A.rms(x[sel]) * torch.pow(10.0, torch.empty(len(sel), device=dev).uniform_(-15, 0) / 20))[:, None, None]
        w = A.wind(256, 9, win, dev)
        x = x + w * (A.rms(x) * torch.pow(10.0, torch.empty(256, device=dev).uniform_(-10, 10) / 20)
                     * (torch.rand(256, device=dev) < 0.4).float())[:, None, None]
        Xs.append(size_features(fe, x))
        ys += [CLASSES.index(GROUP[c]) for c in md["cls"]]
    X, y = np.concatenate(Xs), np.array(ys)
    print(f"synthetic training set {X.shape} in {time.time() - t0:.0f}s, {Counter(CLASSES[i] for i in y)}", flush=True)
    n_val = len(X) // 6
    clf = HistGradientBoostingClassifier(max_depth=8, min_samples_leaf=100, max_iter=600, learning_rate=0.08,
                                         early_stopping=True, validation_fraction=0.15, random_state=0)
    clf.fit(X[n_val:], y[n_val:])
    acc_syn = float((clf.predict(X[:n_val]) == y[:n_val]).mean())
    res = dict(classes=CLASSES, synthetic_heldout_acc=acc_syn, real={})
    print(f"synthetic held-out accuracy {acc_syn:.3f}", flush=True)

    def judge(name, W, truth, snr_db=10.0):
        rows = defaultdict(int)
        for i in range(0, len(W), 128):
            s = render_array(W[i:i + 128].to(dev), max_dist_m=5.01, realism=NEAR)
            b = neg.draw(len(s), win)
            x = b + s * (A.rms(b) * 10 ** (snr_db / 20))[:, None, None]
            for p in clf.predict(size_features(fe, x)):
                rows[CLASSES[p]] += 1
        n = sum(rows.values())
        res["real"][name] = dict(truth=truth, n=n, acc=rows[truth] / max(n, 1), pred=dict(rows), snr_db=snr_db)
        print(f"{name:12s} truth {truth:10s} acc {rows[truth] / max(n, 1):.2f}  pred {dict(rows)}", flush=True)

    # our own real drones (array recordings as they are, sum beam + 8 mics) -> consumer
    dsplit = make_split(index, "synth_to_real")
    drones = [e for e in dsplit["test"] if e["label"] == "drone"]
    dd = T.load_sessions(drones, a.cache, "cpu")
    for model in ("phantom", "chinese"):
        ids = {e["id"] for e in drones if e.get("model") == model}
        W = [T.windows(v, win, FS // 2)[1] for k, v in dd.items() if k[0] in ids]
        if W:
            Wc = torch.cat(W)
            Wc = Wc[torch.randperm(len(Wc))[:600]]
            pr = Counter()
            for i in range(0, len(Wc), 128):
                pr.update(CLASSES[p] for p in clf.predict(size_features(fe, Wc[i:i + 128].to(dev))))
            n = sum(pr.values())
            res["real"][f"ours_{model}"] = dict(truth="consumer", n=n, acc=pr["consumer"] / n, pred=dict(pr))
            print(f"ours_{model:7s} truth consumer   acc {pr['consumer'] / n:.2f}  pred {dict(pr)}", flush=True)
    if a.public:
        for code, cl in collect(a.public).items():
            if code not in REAL_TRUTH:
                continue
            Wp = np.concatenate([drone_windows(c, win, FS // 2) for c in cl if len(c) >= win])
            judge(f"public_{code}", torch.from_numpy(Wp[np.random.permutation(len(Wp))[:400]]), REAL_TRUTH[code])
    pickle.dump(dict(clf=clf, classes=CLASSES, feat_kw=WIDE), open(os.path.join(a.out, "size_clf.pkl"), "wb"))
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
