"""Gradient-boosted decision trees on interpretable physics features, as an alternative
or complementary detector to the CNN.

Features per array window (30; broadband level features dropped): harmonic-comb strength / prominence / stability, fundamental
and its drift, second-comb strength, per-band tonal excess, single-mic tonal excess,
spatial coherence, level, and a wind index. Trees are trained on the same augmented
batches as the CNN (wind, range, RPM shift, mixing), so the comparison is like-for-like.
Depth / leaf-size limits (tree pruning) and the iteration count (early stopping) are
chosen on the validation sessions, never on the test drone model.

python tree_head.py --cache CACHE --fold phantom_to_chinese --out runs/tree_p2c [--cnn runs/p2c_long_s0/model.pt]
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402
from skyear.data import make_split  # noqa: E402
from skyear.features import FeatureExtractor  # noqa: E402
from skyear.model import DroneNet  # noqa: E402

FS = 16000
BANDS = [(50, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 4000)]  # v2/v3 trees (kept for old pickles)
# v4 WIDE: also 20-50 Hz (agri / heavy-lift BPF) and 4-7 kHz (FPV harmonics, motor tones)
BANDS_WIDE = [(20, 50), (50, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 7000)]


def bands_for(feat_kw):
    return BANDS_WIDE if (feat_kw or {}).get("harm_norm") == "robust" else BANDS


def _all_names(bands):
    return (["comb_top1_db", "comb_prominence_db", "comb_std_db", "comb_second_db", "f0_hz", "f0_drift_rel",
             "comb_t_std", "comb_t_frac6", "comb_t_min"]
            + [f"{n}_{lo}_{hi}" for lo, hi in bands for n in ("tonal_sum", "tonal_mic", "peaks", "coh", "level")]
            + ["wind_index_db", "level_slope"])


def keep_for(bands):
    # broadband level features mostly encode the site's ambient spectrum (a date/site shortcut): drop them
    return [i for i, n in enumerate(_all_names(bands)) if not n.startswith("level")]


def names_for(bands):
    al = _all_names(bands)
    return [al[i] for i in keep_for(bands)]


NAMES = names_for(BANDS)
KEEP = keep_for(BANDS)


@torch.no_grad()
def handcrafted(fe: FeatureExtractor, x: torch.Tensor, bands=None) -> torch.Tensor:
    bands = BANDS if bands is None else bands
    feats, harm = fe(x)
    W0, Wm, coh, lvl = feats[:, 0] * 10, feats[:, 1] * 10, feats[:, 2], feats[:, 3] * 20
    Hm = harm.mean(-1)
    top1, i1 = Hm.max(-1)
    grid = fe.f0_grid
    f0 = grid[i1]
    r = grid[None, :] / f0[:, None]
    near = ((r - 1).abs() < 0.06) | ((r / 2 - 1).abs() < 0.06) | ((r * 2 - 1).abs() < 0.06)
    second = Hm.masked_fill(near, -1e9).max(-1).values
    hb = harm.gather(1, i1[:, None, None].expand(-1, 1, harm.shape[2])).squeeze(1)
    f0_t = grid[harm.argmax(1)]
    cols = [top1, top1 - Hm.median(-1).values, Hm.std(-1), second, f0, f0_t.std(-1) / f0,
            hb.std(-1), (hb > 6).float().mean(-1), hb.min(-1).values]
    fr = torch.arange(fe.b0, fe.b1, device=x.device) * fe.bin_hz
    for lo, hi in bands:
        m = (fr >= lo) & (fr < hi)
        cols += [W0[:, m].clamp(min=0).mean((1, 2)), Wm[:, m].clamp(min=0).mean((1, 2)),
                 (W0[:, m].mean(-1) > 6).float().sum(-1), coh[:, m].mean((1, 2)), lvl[:, m].mean((1, 2))]
    X = torch.fft.rfft(x.float(), dim=-1)
    f = torch.fft.rfftfreq(x.shape[-1], 1 / FS, device=x.device)
    b = (f > 20) & (f < 200)
    ps = X[:, 0, b].abs().square().sum(-1)
    pm = X[:, 1:, b].abs().square().sum(-1).mean(-1)
    cols.append(10 * torch.log10(pm / ps.clamp(min=1e-9)))
    lv = lvl.mean(-1)  # [B, F]
    cols.append(lv[:, fr >= 1000].mean(-1) - lv[:, fr < 500].mean(-1))
    F_ = torch.stack(cols, 1).float()
    return F_[:, keep_for(bands)]


class TreeModel(torch.nn.Module):
    """nn.Module wrapper so train.evaluate() can score the trees like the CNN."""

    def __init__(self, clf, fe, bands=None):
        super().__init__()
        self.clf, self.fe, self.bands = clf, fe, (BANDS if bands is None else bands)

    def forward(self, x, return_feats=False):
        F_ = handcrafted(self.fe, x, self.bands).cpu().numpy()
        p = np.clip(self.clf.predict_proba(F_)[:, 1], 1e-4, 1 - 1e-4)
        logit = torch.from_numpy(np.log(p / (1 - p))).float().to(x.device)
        if return_feats:
            return logit, self.fe(x)[1]
        return logit


class Fused(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b

    def forward(self, x, return_feats=False):
        la, harm = self.a(x, return_feats=True)
        lb = self.b(x)
        logit = (la.float() + lb.float()) / 2
        return (logit, harm) if return_feats else logit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cnn", default=None, help="CNN checkpoint of the SAME fold, for fusion")
    ap.add_argument("--batches", type=int, default=400)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feat", default="base", choices=["base", "wide", "wide_v3"])
    ap.add_argument("--render", default="v4", choices=["v3", "v4"])
    ap.add_argument("--synth", type=float, default=0.0)
    ap.add_argument("--noise", default=None, help="noise bank .npz (ESC-50 folds 1-4)")
    ap.add_argument("--p_ext", type=float, default=0.5)
    ap.add_argument("--load_tree", default=None, help="skip training, load this tree.pkl (e.g. to re-fuse with another CNN)")
    # run_v4.sh shares the CNN argument list with the tree trainer.
    ap.add_argument("--ohem", type=float, help="CNN-only loss weight, ignored for boosted trees")
    a = ap.parse_args()
    if a.ohem is not None:
        print("CNN-only --ohem ignored for boosted trees", flush=True)
    torch.set_num_threads(int(os.environ.get("TRAIN_THREADS", "6")))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    cfg = dict(rpm=(0.8, 1.25), max_extra_db=30.0, p_range=0.7, p_mix=0.7, p_wind=0.5, wind_db=(-10.0, 20.0),
               p_synth=a.synth, p_hum=0.15, render=a.render)
    from skyear.features import BASE, WIDE
    from skyear.features import WIDE_V3
    feat_kw = dict({"wide": WIDE, "wide_v3": WIDE_V3}.get(a.feat, BASE))
    index = json.load(open(os.path.join(a.cache, "index.json")))
    split = make_split(index, a.fold, val=True)
    data = T.load_sessions(split["train"] + split["val"] + split["test"] + split["hard"], a.cache, dev)
    tr = {e["id"] for e in split["train"]}
    pos = T.Sampler({k: v for k, v in data.items() if k[0] in tr}, split["train"], "drone", dev)
    neg = T.Sampler({k: v for k, v in data.items() if k[0] in tr}, split["train"], "background", dev)
    fe = FeatureExtractor(**feat_kw).to(dev)
    synth = None
    if a.synth > 0 or a.fold == "synth_to_real":
        from skyear.synth import SynthBank
        synth = SynthBank(8000, int(32000 * 1.3), device=dev, seed=a.seed, realism=a.render)
    noise = None
    if a.noise:
        from skyear.noise import NoiseBank
        noise = NoiseBank(a.noise, device=dev, train=True)
        cfg["p_ext"] = a.p_ext
    if a.load_tree:
        tk = pickle.load(open(a.load_tree, "rb"))
        clf = tk["clf"]
        fe = FeatureExtractor(**tk.get("feat_kw", BASE)).to(dev)
        bands = tk.get("bands", BANDS)
        out = dict(fold=a.fold, loaded=a.load_tree)
        split_eval = make_split(index, a.fold)
        ck = torch.load(a.cnn, map_location=dev)
        cnn = DroneNet(feat_kw=ck.get("feat_kw"), width=ck.get("width", 32)).to(dev).eval()
        cnn.load_state_dict(ck["model"])
        out["cnn"] = a.cnn
        out["eval_cnn_plus_tree"] = T.evaluate(Fused(cnn, TreeModel(clf, fe, bands)), split_eval, data, 32000, 8000, dev,
                                               np.random.default_rng(a.seed))
        print("CNN+TREE test:", json.dumps(out["eval_cnn_plus_tree"]["model_fused_3arrays"]), flush=True)
        json.dump(out, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
        return
    bands = bands_for(feat_kw)
    names = names_for(bands)
    t0 = time.time()
    Xs, ys = [], []
    for i in range(a.batches):
        x, y = T.make_batch(pos, neg, a.bs, 32000, cfg, synth, noise)
        Xs.append(handcrafted(fe, x, bands).cpu().numpy())
        ys.append(y.cpu().numpy())
        if (i + 1) % 50 == 0:
            print(f"features {i + 1}/{a.batches} batches {time.time() - t0:.0f}s", flush=True)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    ok = np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    print(f"train matrix {X.shape}, positives {y.mean():.2f}", flush=True)
    val = T.build_val(split["val"], data, 32000, 8000, seed=a.seed, render=a.render)
    # pruning grid: depth / leaf-size limits, early-stopped boosting; pick on validation
    grid = [dict(max_depth=d, min_samples_leaf=l) for d in (3, 5, 8) for l in (20, 200)]
    results, best = [], None
    for g in grid:
        clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=1500, l2_regularization=1.0,
                                             early_stopping=True, validation_fraction=0.15, n_iter_no_change=40,
                                             random_state=a.seed, **g)
        clf.fit(X, y)
        v = T.validate(TreeModel(clf, fe, bands), val, dev, seed=a.seed)
        results.append(dict(**g, n_iter=int(clf.n_iter_), val=v))
        print(f"tree {g} iters {clf.n_iter_}: val score {v['score']:.4f} "
              f"(clean {v['auc_clean']:.4f} range20 {v['auc_range20']:.4f} wind20 {v['auc_wind20']:.4f})", flush=True)
        if best is None or v["score"] > best[0]:
            best = (v["score"], g, clf)
    clf = best[2]
    pickle.dump(dict(clf=clf, feature_names=names, params=best[1], feat_kw=feat_kw, bands=bands), open(os.path.join(a.out, "tree.pkl"), "wb"))
    split_eval = make_split(index, a.fold)  # same test sessions as the CNN runs
    rng = np.random.default_rng(a.seed)
    out = dict(fold=a.fold, grid=results, chosen=best[1], feature_names=names, bands=bands)
    if not split_eval["test"]:  # fold 'all': final trees, nothing held out to test on
        json.dump(out, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
        print("saved (no test split)", a.out)
        return
    out["eval_tree"] = T.evaluate(TreeModel(clf, fe, bands), split_eval, data, 32000, 8000, dev, rng)
    print("TREE test:", json.dumps(out["eval_tree"]["model_fused_3arrays"]), flush=True)
    if a.cnn:
        ck = torch.load(a.cnn, map_location=dev)
        cnn = DroneNet(feat_kw=ck.get("feat_kw"), width=ck.get("width", 32)).to(dev).eval()
        cnn.load_state_dict(ck["model"])
        out["cnn"] = a.cnn
        out["eval_cnn_plus_tree"] = T.evaluate(Fused(cnn, TreeModel(clf, fe, bands)), split_eval, data, 32000, 8000, dev,
                                               np.random.default_rng(a.seed))
        print("CNN+TREE test:", json.dumps(out["eval_cnn_plus_tree"]["model_fused_3arrays"]), flush=True)
    json.dump(out, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
