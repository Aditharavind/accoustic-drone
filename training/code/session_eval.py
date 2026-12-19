"""Session-level, fixed-threshold evaluation of the SkyEar360 detector (3 arrays fused, M-of-N alarm).

Unlike train.evaluate() (window ROC, threshold picked on the test negatives themselves), every threshold
here is fixed WITHOUT looking at the scored test sessions:
  pooled_val          calib_q quantile of the fused logit pooled over the split's validation backgrounds
  site_separate_clip  per test-background date: one background session of that date is the calibration
                      clip (longest, or first by id); the OTHER backgrounds of that date and all test
                      drones are scored against it; the clip itself is never scored under that threshold
Per test session: detection / time to first alarm (drones), alarm onsets per hour (backgrounds).
Fault sessions (split['fault']) appear only in the separate 'fault_sessions' section.

python session_eval.py --cache CACHE --fold phantom_to_chinese --model runs/p2c_s0/model.pt runs/p2c_s1/model.pt \
    [--tree runs/tree_p2c/tree.pkl] --out runs/session_eval_p2c.json [--m 3 --n 5 --win_s 2 --hop_s 0.5 --calib_q 0.995]
python session_eval.py --selftest        (synthetic CPU test, writes only under SELFTEST_DIR)
"""
import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402
from skyear.data import BG_TEST_DATES, make_split  # noqa: E402
from skyear.model import DroneNet  # noqa: E402

FS = 16000
FOLDS = ("phantom_to_chinese", "chinese_to_phantom", "synth_to_real")
SELFTEST_DIR = "/tmp/claude-1000/s/288187875094/scratchpad/session_eval_test"
ROC_NOTE = ("roc_comparison (window AUC, Pd@1% / Pd@0.1% FPR) uses a threshold chosen on the test negatives "
            "themselves: it is ONLY a comparison metric between detectors, not an operating point. The 0.1% "
            "tail is uncertain: with few negative windows only a handful of windows lie above it "
            "(see expected_neg_windows_above_0_1pct). Session-level results under fixed thresholds are the "
            "deployment-relevant numbers.")


# ---------------------------------------------------------------- detector
class Detector:
    """CNN ensemble = mean logit; with a tree, logit = (cnn + tree) / 2 (as infer.py)."""

    def __init__(self, models, tree=None):
        self.models, self.tree = models, tree

    @torch.no_grad()
    def __call__(self, X):
        lt = torch.stack([m(X).float() for m in self.models]).mean(0)
        if self.tree is not None:
            lt = (lt + self.tree(X).float().to(lt.device)) / 2
        return lt.float().cpu().numpy()


def _sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def load_detector(model_paths, tree_path, fold, dev, allow_fold_mismatch=False):
    """Loads CNN checkpoints (+ optional tree). Exits on a missing artifact or a checkpoint of another fold."""
    for p in model_paths:
        if not os.path.exists(p):
            sys.exit(f"ERROR: checkpoint {p} not found (benchmark invalid)")
    if tree_path and not os.path.exists(tree_path):  # CONTEXT.md 12: a missing mandatory artifact invalidates the run
        sys.exit(f"ERROR: tree {tree_path} not found (benchmark invalid; pass no --tree for an explicit CNN-only run)")
    models, info = [], []
    for p in model_paths:
        ck = torch.load(p, map_location=dev, weights_only=False)
        ck_fold = (ck.get("args") or {}).get("fold")
        if ck_fold != fold and not allow_fold_mismatch:
            sys.exit(f"ERROR: checkpoint {p} was trained on fold '{ck_fold}', evaluating fold '{fold}' "
                     f"(benchmark invalid; --allow_fold_mismatch to override)")
        m = DroneNet(feat_kw=ck.get("feat_kw"), width=ck.get("width", 32)).to(dev).eval()
        m.load_state_dict(ck["model"])
        models.append(m)
        info.append(dict(path=os.path.abspath(p), sha1=_sha1(p), fold=ck_fold, step=ck.get("step"),
                         width=ck.get("width", 32), feat_kw=ck.get("feat_kw")))
    tree, tinfo = None, None
    if tree_path:
        from skyear.features import FeatureExtractor
        from tree_head import TreeModel
        tk = pickle.load(open(tree_path, "rb"))
        tree = TreeModel(tk["clf"], FeatureExtractor(**tk.get("feat_kw", {})).to(dev), tk.get("bands"))
        tinfo = dict(path=os.path.abspath(tree_path), sha1=_sha1(tree_path), feat_kw=tk.get("feat_kw"),
                     bands=tk.get("bands"), params=tk.get("params"))
    return Detector(models, tree), info, tinfo


# ---------------------------------------------------------------- scoring (once per session/array)
def n_windows(T_, win, hop):
    return (T_ - win) // hop + 1 if T_ >= win else 0


def score_array(x, scorer, win, hop, bs, dev, zero_frac=0.2):
    """x [9, T] fp16 (cpu) -> logits [n], alive [n]. Same window starts as train.windows()."""
    n = n_windows(x.shape[1], win, hop)
    if n == 0:
        return np.zeros(0, np.float32), np.zeros(0, bool)
    U = x.unfold(1, win, hop)  # [9, n, win] view, no copy
    lo, al = [], []
    for i in range(0, n, bs):
        Xb = U[:, i:i + bs].permute(1, 0, 2).contiguous().to(dev, non_blocking=True).float()
        # zero-filled gaps are missing data, not silence (CONTEXT.md 12): array alive if < 20 % exact zeros in mics 1..8
        al.append(((Xb[:, 1:] == 0).float().mean((1, 2)) < zero_frac).cpu().numpy())
        lo.append(np.asarray(scorer(Xb), np.float32))
    return np.concatenate(lo), np.concatenate(al)


def score_entries(entries, cache, scorer, win, hop, bs, dev, zero_frac, store, log=print):
    """store[(sid, arr)] = dict(logit, alive, T). Each (session, array) is scored once."""
    for e in entries:
        todo = [a for a in e["arrays"] if (e["id"], a) not in store]
        if not todo:
            continue
        t0 = time.time()
        data = T.load_sessions([dict(e, arrays=todo)], cache, "cpu")
        for arr in todo:
            x = data.get((e["id"], arr))
            if x is None:
                continue
            lo, al = score_array(x, scorer, win, hop, bs, dev, zero_frac)
            store[(e["id"], arr)] = dict(logit=lo, alive=al, T=int(x.shape[1]))
        del data
        log(f"scored {e['id']} arrays {[a for a in todo if (e['id'], a) in store]} in {time.time() - t0:.1f}s")


def fuse(e, store):
    """Fused logit per time step = mean over arrays alive in that window; BLIND if none alive."""
    keys = [(e["id"], a) for a in e["arrays"]]
    lens = [len(store[k]["logit"]) for k in keys if k in store]
    n = max(lens) if lens else 0
    L = np.full((len(keys), n), np.nan, np.float32)
    A = np.zeros((len(keys), n), bool)
    nonfinite = 0
    for i, k in enumerate(keys):
        if k in store:
            lo, al = store[k]["logit"], store[k]["alive"]
            L[i, :len(lo)] = lo
            ok = al & np.isfinite(lo)
            nonfinite += int((al & ~np.isfinite(lo)).sum())
            A[i, :len(lo)] = ok
    cnt = A.sum(0)
    fused = np.where(cnt > 0, np.where(A, L, 0).sum(0) / np.maximum(cnt, 1), np.nan).astype(np.float32)
    T_max = max([store[k]["T"] for k in keys if k in store], default=0)
    return dict(fused=fused, blind=cnt == 0, n_alive=cnt, per_array_alive={k[1]: float(A[i].mean()) if n else None
                                                                           for i, k in enumerate(keys)},
                arrays_in_cache=[k[1] for k in keys if k in store], T=T_max, nonfinite_alive=nonfinite)


# ---------------------------------------------------------------- alarm logic
def alarm_track(fused, blind, thr, m, n):
    """M-of-N over the votes (fused > thr). BLIND step: no vote, history cleared, no alarm (infer.py)."""
    alarm = np.zeros(len(fused), bool)
    hist = []
    for k in range(len(fused)):
        if blind[k]:
            hist.clear()
            continue
        hist.append(bool(fused[k] > thr))
        if len(hist) > n:
            hist.pop(0)
        alarm[k] = sum(hist) >= m
    onset = alarm & ~np.concatenate([[False], alarm[:-1]])
    return alarm, onset


# ---------------------------------------------------------------- per-session statistics
def qc_stats(e):
    pa, miss_t, tot_t, disc = {}, 0, 0, 0
    for arr, q in (e.get("qc") or {}).items():
        if not isinstance(q, dict):
            continue
        tot = q.get("packets", 0) + q.get("missing", 0)
        pa[arr] = round(100.0 * q.get("missing", 0) / tot, 3) if tot else None
        miss_t += q.get("missing", 0)
        tot_t += tot
        disc += q.get("discontinuities", 0)
    return dict(packet_loss_pct=round(100.0 * miss_t / tot_t, 3) if tot_t else None, packet_loss_pct_per_array=pa,
                discontinuities=disc)


def base_record(e, F, hop_s, kind):
    n = len(F["fused"])
    exp = max(len(e["arrays"]), 1)
    return dict(id=e["id"], label=e["label"], date=e["date"], drone_model=e.get("model"), kind=kind,
                duration_min=round(F["T"] / FS / 60, 3), meta_duration_s=e.get("duration_s"), n_steps=n,
                arrays_expected=list(e["arrays"]), arrays_in_cache=F["arrays_in_cache"],
                arrays_alive_frac=round(float((F["n_alive"] / exp).mean()), 4) if n else None,
                per_array_alive_frac={k: (round(v, 4) if v is not None else None)
                                      for k, v in F["per_array_alive"].items()},
                blind_frac=round(float(F["blind"].mean()), 4) if n else None,
                observed_min=round(float((~F["blind"]).sum()) * hop_s / 60, 3),
                no_data=bool(n == 0 or F["blind"].all()), **qc_stats(e))


def threshold_record(base, F, thr, a, win_s, hop_s):
    r = dict(base)
    fused, blind = F["fused"], F["blind"]
    obs = ~blind
    alarm, onset = alarm_track(fused, blind, thr, a.m, a.n)
    above = float((fused[obs] > thr).mean()) if obs.any() else None
    r["frac_windows_above_thr"] = round(above, 4) if above is not None else None
    r["alarm_time_frac"] = round(float(alarm[obs].mean()), 4) if obs.any() else None
    r["alarm_onsets"] = int(onset.sum())
    # counts for CONTEXT.md sec. 13 reporting: unavailable (BLIND) steps stay in the denominator
    r["n_alarm_steps"] = int(alarm.sum())
    r["alarm_coverage_all_steps"] = round(float(alarm.mean()), 4) if len(alarm) else None
    r["alarm_seconds"] = round(float(alarm.sum()) * hop_s, 3)
    if base["label"] == "drone":
        k = np.flatnonzero(alarm)
        r["detected"] = bool(len(k))
        # first available alarm: window start + window duration of the window that completes the M-of-N vote
        r["time_to_first_alarm_s"] = round(float(k[0] * hop_s + win_s), 3) if len(k) else None
    else:
        r["bg_minutes"] = base["duration_min"]
        r["bg_minutes_observed"] = base["observed_min"]
        h = base["observed_min"] / 60
        r["onsets_per_hour"] = round(r["alarm_onsets"] / h, 3) if h > 0 else None
    return r


def _med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def summarize(recs):
    d = [r for r in recs if r["label"] == "drone" and not r["no_data"]]
    b = [r for r in recs if r["label"] == "background" and not r["no_data"]]
    out = dict(no_data_sessions=[r["id"] for r in recs if r["no_data"]])
    per = {}
    for mdl in sorted({str(r["drone_model"]) for r in d}):
        g = [r for r in d if str(r["drone_model"]) == mdl]
        nd = sum(r["detected"] for r in g)
        per[mdl] = dict(n_sessions=len(g), n_detected=nd, detection_rate=round(nd / len(g), 4),
                        median_time_to_first_alarm_s=_med([r["time_to_first_alarm_s"] for r in g]),
                        median_frac_windows_above_thr=_med([r["frac_windows_above_thr"] for r in g]),
                        missed=[r["id"] for r in g if not r["detected"]])
    weakest = None
    if per:
        wm = min(per, key=lambda k: (per[k]["detection_rate"], per[k]["median_frac_windows_above_thr"] or 0.0))
        weakest = dict(drone_model=wm, **{k: per[wm][k] for k in ("n_sessions", "n_detected", "detection_rate",
                                                                    "median_frac_windows_above_thr", "missed")})
    nd = sum(r["detected"] for r in d)
    na = sum(r["n_alarm_steps"] for r in d)
    ns = sum(r["n_steps"] for r in d)
    cov = [r["alarm_coverage_all_steps"] for r in d if r["alarm_coverage_all_steps"] is not None]
    out["drones"] = dict(n_sessions=len(d), n_detected=nd, detection_rate=round(nd / len(d), 4) if d else None,
                         # overlapping windows, not independent trials; not comparable with clip-level F1
                         pooled_window_coverage=f"{na}/{ns}", pooled_window_coverage_frac=round(na / ns, 4) if ns else None,
                         session_equal_weight_coverage=round(float(np.mean(cov)), 4) if cov else None,
                         per_session_coverage={r["id"]: f'{r["n_alarm_steps"]}/{r["n_steps"]}' for r in d},
                         median_time_to_first_alarm_s=_med([r["time_to_first_alarm_s"] for r in d]),
                         per_model=per, weakest_drone_group=weakest)
    obs_h = sum(r["bg_minutes_observed"] for r in b) / 60
    wall_h = sum(r["bg_minutes"] for r in b) / 60
    on = sum(r["alarm_onsets"] for r in b)
    per_date = {}
    for dt in sorted({r["date"] for r in b}):
        g = [r for r in b if r["date"] == dt]
        h = sum(r["bg_minutes_observed"] for r in g) / 60
        o = sum(r["alarm_onsets"] for r in g)
        per_date[dt] = dict(n_sessions=len(g), onsets=o, hours_observed=round(h, 4),
                            onsets_per_hour=round(o / h, 3) if h > 0 else None)
    out["background"] = dict(n_sessions=len(b), total_alarm_onsets=on,
                             false_alarm_seconds=round(sum(r["alarm_seconds"] for r in b), 3),
                             hours_observed=round(obs_h, 4),
                             hours_wallclock=round(wall_h, 4),
                             false_alarm_onsets_per_hour=round(on / obs_h, 3) if obs_h > 0 else None,
                             per_date=per_date)
    return out


# ---------------------------------------------------------------- thresholds
def q_of(F, q):
    f = F["fused"][~F["blind"]]
    return float(np.quantile(f, q)) if len(f) else None


def pick_clip(cands, fused, rule):
    ok = [e for e in cands if (~fused[e["id"]]["blind"]).any()]
    if not ok:
        return None
    if rule == "first":
        return sorted(ok, key=lambda e: e["id"])[0]
    return sorted(ok, key=lambda e: (-int((~fused[e["id"]]["blind"]).sum()), e["id"]))[0]


def roc_comparison(test, fused):
    pos = [fused[e["id"]]["fused"][~fused[e["id"]]["blind"]] for e in test if e["label"] == "drone"]
    neg = [fused[e["id"]]["fused"][~fused[e["id"]]["blind"]] for e in test if e["label"] == "background"]
    pos = np.concatenate(pos) if pos else np.zeros(0)
    neg = np.concatenate(neg) if neg else np.zeros(0)
    if not len(pos) or not len(neg):
        return dict(note=ROC_NOTE, n_pos_windows=len(pos), n_neg_windows=len(neg))
    p1, t1 = T.pd_at_fpr(pos, neg, 0.01)
    p01, t01 = T.pd_at_fpr(pos, neg, 0.001)
    return dict(note=ROC_NOTE, auc=T.auc(pos, neg), pd_at_fpr1pct=p1, thr_fpr1pct=t1, pd_at_fpr0_1pct=p01,
                thr_fpr0_1pct=t01, n_pos_windows=int(len(pos)), n_neg_windows=int(len(neg)),
                expected_neg_windows_above_1pct=round(len(neg) * 0.01, 1),
                expected_neg_windows_above_0_1pct=round(len(neg) * 0.001, 1))


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------- main evaluation
def evaluate(a, scorer, dev, model_info=None, tree_info=None, log=print):
    win, hop = int(a.win_s * FS), int(a.hop_s * FS)
    index = json.load(open(os.path.join(a.cache, "index.json")))
    split = make_split(index, a.fold, val=True)  # val=True only moves TRAINING sessions; test is unchanged
    test_ids = {e["id"] for e in split["test"]}
    assert test_ids == {e["id"] for e in make_split(index, a.fold)["test"]}
    fault_ids = {e["id"] for e in split["fault"]}
    assert not test_ids & fault_ids
    val_bg = [e for e in split["val"] if e["label"] == "background"]
    if a.calib_sessions:  # matched comparison: explicit outdoor calibration set (e.g. reports/hybrid_comparison.json)
        byid = {e["id"]: e for e in index}
        miss = [i for i in a.calib_sessions if i not in byid]
        if miss:
            sys.exit(f"ERROR: calibration sessions not in index: {miss}")
        val_bg = [byid[i] for i in a.calib_sessions]
        if test_ids & set(a.calib_sessions):
            sys.exit("ERROR: calibration sessions overlap the test sessions")
    test = sorted(split["test"], key=lambda e: e["id"])
    fault = sorted(split["fault"], key=lambda e: e["id"])
    warnings = []
    if not val_bg:
        warnings.append("no validation background sessions: pooled_val threshold undefined")
    store = {}
    score_entries(val_bg + test + fault, a.cache, scorer, win, hop, a.bs, dev, a.zero_frac, store, log)
    fused = {e["id"]: fuse(e, store) for e in val_bg + test + fault}
    for sid, F in fused.items():
        if F["nonfinite_alive"]:
            warnings.append(f"{sid}: {F['nonfinite_alive']} alive windows had non-finite logits (treated as not alive)")
        if not F["arrays_in_cache"]:
            warnings.append(f"{sid}: no array in the cache")

    # (c) per validation background diagnostics + (a) pooled threshold
    pooled = np.concatenate([fused[e["id"]]["fused"][~fused[e["id"]]["blind"]] for e in val_bg]) if val_bg else np.zeros(0)
    thr_pool = float(np.quantile(pooled, a.calib_q)) if len(pooled) else None
    val_diag = []
    for e in sorted(val_bg, key=lambda e: e["id"]):
        F = fused[e["id"]]
        f = F["fused"][~F["blind"]]
        rest = np.concatenate([fused[o["id"]]["fused"][~fused[o["id"]]["blind"]] for o in val_bg if o is not e] or [np.zeros(0)])
        val_diag.append(dict(id=e["id"], date=e["date"], duration_min=round(F["T"] / FS / 60, 3), n_windows=int(len(f)),
                             arrays_alive_frac=round(float((F["n_alive"] / max(len(e["arrays"]), 1)).mean()), 4) if len(F["fused"]) else None,
                             median_logit=float(np.median(f)) if len(f) else None,
                             q_logit=float(np.quantile(f, a.calib_q)) if len(f) else None,
                             max_logit=float(f.max()) if len(f) else None,
                             frac_above_pooled_thr=float((f > thr_pool).mean()) if len(f) and thr_pool is not None else None,
                             pooled_q_without_this_session=float(np.quantile(rest, a.calib_q)) if len(rest) else None,
                             **qc_stats(e)))
    meds = [v["median_logit"] for v in val_diag if v["median_logit"] is not None]
    if len(meds) >= 2:
        mm = float(np.median(meds))
        for v in val_diag:
            if v["median_logit"] is not None and v["median_logit"] - mm > 3.0:
                warnings.append(f"validation background {v['id']} median logit {v['median_logit']:.2f} is "
                                f"{v['median_logit'] - mm:.1f} above the median of validation medians ({mm:.2f}): "
                                f"it inflates the pooled threshold (pooled without it: {v['pooled_q_without_this_session']})")

    base = {e["id"]: base_record(e, fused[e["id"]], a.hop_s, "test") for e in test}
    results, thresholds = {}, {}
    if thr_pool is not None:
        thresholds["pooled_val"] = dict(thr_logit=thr_pool, q=a.calib_q, n_windows=int(len(pooled)),
                                        n_sessions=len(val_bg), sessions=sorted(e["id"] for e in val_bg))
        recs = [threshold_record(base[e["id"]], fused[e["id"]], thr_pool, a, a.win_s, a.hop_s) for e in test]
        results["pooled_val"] = dict(thr_logit=thr_pool, sessions=recs, summary=summarize(recs))

    # (b) site-separate calibration clip, per test background date
    thresholds["site_separate_clip"], results["site_separate_clip"] = {}, {}
    test_bg = [e for e in test if e["label"] == "background"]
    test_dr = [e for e in test if e["label"] == "drone"]
    clips = {}
    for dt in sorted({e["date"] for e in test_bg}):
        same = [e for e in test_bg if e["date"] == dt]
        clip = pick_clip(same, fused, a.calib_pick)
        if clip is None:
            warnings.append(f"site_separate_clip {dt}: no usable background session")
            continue
        thr = q_of(fused[clip["id"]], a.calib_q)
        clips[dt] = (clip, thr)
        scored = [e for e in same if e["id"] != clip["id"]] + test_dr
        if len(same) == 1:
            warnings.append(f"site_separate_clip {dt}: only one background session (used as clip): "
                            f"no background left to measure false alarms")
        thresholds["site_separate_clip"][dt] = dict(
            thr_logit=thr, q=a.calib_q, calib_session=clip["id"], calib_pick_rule=a.calib_pick,
            calib_minutes=round(fused[clip["id"]]["T"] / FS / 60, 3),
            n_windows=int((~fused[clip["id"]]["blind"]).sum()),
            scored_background_sessions=[e["id"] for e in same if e["id"] != clip["id"]],
            scored_drone_sessions=[e["id"] for e in test_dr])
        recs = [threshold_record(base[e["id"]], fused[e["id"]], thr, a, a.win_s, a.hop_s) for e in scored]
        assert clip["id"] not in {r["id"] for r in recs}
        results["site_separate_clip"][dt] = dict(thr_logit=thr, calib_session=clip["id"], sessions=recs,
                                                 summary=summarize(recs))

    # fault sessions: separate, labelled as fault tests
    src_dst = {"phantom_to_chinese": "chinese", "chinese_to_phantom": "phantom", "synth_to_real": "*"}[a.fold]

    def in_scope(e):
        if e["label"] == "drone":
            return src_dst == "*" or e.get("model") == src_dst
        return e["date"] in BG_TEST_DATES[a.fold]

    fb = {e["id"]: dict(base_record(e, fused[e["id"]], a.hop_s, "fault_test"), in_fold_scope=in_scope(e)) for e in fault}
    fres = {}
    if thr_pool is not None:
        recs = [threshold_record(fb[e["id"]], fused[e["id"]], thr_pool, a, a.win_s, a.hop_s) for e in fault]
        fres["pooled_val"] = dict(thr_logit=thr_pool, sessions=recs,
                                  summary_in_fold_scope=summarize([r for r in recs if r["in_fold_scope"]]))
    fres["site_separate_clip"] = {}
    for dt, (clip, thr) in clips.items():
        sel = [e for e in fault if e["label"] == "drone" or e["date"] == dt]
        recs = [threshold_record(fb[e["id"]], fused[e["id"]], thr, a, a.win_s, a.hop_s) for e in sel]
        fres["site_separate_clip"][dt] = dict(thr_logit=thr, calib_session=clip["id"], sessions=recs,
                                              summary_in_fold_scope=summarize([r for r in recs if r["in_fold_scope"]]))

    out = dict(
        meta=dict(script=os.path.abspath(__file__), created=time.strftime("%Y-%m-%d %H:%M:%S"), fold=a.fold,
                  cache=os.path.abspath(a.cache), models=model_info, tree=tree_info,
                  detector="mean logit of CNN ensemble" + (" averaged with tree logit ((cnn+tree)/2)" if tree_info else ""),
                  m=a.m, n=a.n, win_s=a.win_s, hop_s=a.hop_s, calib_q=a.calib_q, calib_pick=a.calib_pick,
                  device=str(dev), batch=a.bs,
                  alive_rule=f"array alive in a window if < {a.zero_frac:.0%} exactly-zero samples in channels 1..8 "
                             "(zero-filled gaps are missing data) and its logit is finite",
                  fusion="fused logit per step = mean over alive arrays",
                  blind_rule="no array alive -> BLIND: no vote, M-of-N history cleared, no alarm",
                  time_to_first_alarm="window start + window duration of the window completing the M-of-N vote, "
                                      "seconds from session start",
                  onsets_per_hour="alarm onsets / non-blind (observed) hours; bg_minutes = wall-clock duration",
                  fault_rule="split['fault'] sessions are excluded from thresholds, results and summaries and "
                             "reported only under fault_sessions"),
        notes=[ROC_NOTE,
               "pooled_val uses only split['val'] background sessions (training dates); site_separate_clip uses one "
               "background clip per test date which is then never scored under that threshold."],
        split=dict(val_background=sorted(e["id"] for e in val_bg), test=[e["id"] for e in test],
                   fault=[e["id"] for e in fault], test_background_dates=list(BG_TEST_DATES[a.fold])),
        validation_background_sessions=val_diag,
        thresholds=thresholds,
        results=results,
        roc_comparison=roc_comparison(test, fused),
        fault_sessions=dict(label="fault_test",
                            note="recordings with heavy packet loss / counter discontinuities (data.is_faulty); "
                                 "same statistics as the main test, NOT included in any main summary. "
                                 "in_fold_scope = would be a test session of this fold if it were clean.",
                            results=fres),
        warnings=warnings,
    )
    return jsonable(out)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache")
    ap.add_argument("--fold", choices=FOLDS)
    ap.add_argument("--model", nargs="+", help="one or more CNN checkpoints (ensemble = mean logit)")
    ap.add_argument("--tree", default=None, help="tree.pkl; logit = (cnn + tree)/2. Missing file -> exit")
    ap.add_argument("--out", help="output JSON path")
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--win_s", type=float, default=2.0)
    ap.add_argument("--hop_s", type=float, default=0.5)
    ap.add_argument("--calib_q", type=float, default=0.995)
    ap.add_argument("--calib_pick", choices=["longest", "first"], default="longest",
                    help="site clip per test date: longest background (ties: first by id) or first by id")
    ap.add_argument("--zero_frac", type=float, default=0.2, help="array dead in a window at >= this zero fraction")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--allow_fold_mismatch", action="store_true")
    ap.add_argument("--calib_sessions", nargs="+", default=None,
                    help="explicit background session ids for the pooled threshold (replaces split['val'] backgrounds)")
    ap.add_argument("--selftest", action="store_true")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.selftest:
        return selftest()
    for k in ("cache", "fold", "model", "out"):
        if getattr(a, k) is None:
            sys.exit(f"ERROR: --{k} is required")
    torch.set_num_threads(int(os.environ.get("TRAIN_THREADS", "6")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    det, minfo, tinfo = load_detector(a.model, a.tree, a.fold, dev, a.allow_fold_mismatch)
    out = evaluate(a, det, dev, minfo, tinfo)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, allow_nan=False)
    print_summary(out)
    print("saved", a.out)
    return out


def print_summary(out):
    for name, r in out["results"].items():
        blocks = {name: r} if name == "pooled_val" else {f"{name}[{k}]": v for k, v in r.items()}
        for nm, b in blocks.items():
            s = b["summary"]
            w = s["drones"]["weakest_drone_group"]
            print(f"{nm}: thr {b['thr_logit']:.3f} | drones {s['drones']['n_detected']}/{s['drones']['n_sessions']} "
                  f"detected, median t_first {s['drones']['median_time_to_first_alarm_s']} s, weakest "
                  f"{w and w['drone_model']} ({w and w['detection_rate']}) | bg FA onsets/h "
                  f"{s['background']['false_alarm_onsets_per_hour']} over {s['background']['hours_observed']} h")
    for w in out["warnings"]:
        print("WARNING:", w)


# ---------------------------------------------------------------- synthetic self-test
def _tone_stub(X):
    """Model-free stand-in for the selftest: peak-to-median of the sum-beam spectrum (any steady tone scores high)."""
    x = X[:, 0].float()
    P = torch.fft.rfft(x * torch.hann_window(x.shape[-1], device=x.device), dim=-1).abs().square()
    f = torch.fft.rfftfreq(x.shape[-1], 1 / FS, device=x.device)
    P = P[:, (f > 50) & (f < 4000)]
    r = 10 * torch.log10(P.max(-1).values / P.median(-1).values.clamp(min=1e-9))
    return ((r - 25) / 2).cpu().numpy()


def _make_cache(root):
    rng = np.random.default_rng(0)
    cache = os.path.join(root, "cache")
    os.makedirs(cache, exist_ok=True)
    index = []

    def qc(missing=0, disc=0, packets=10000):
        return {a: dict(packets=packets, missing=missing, discontinuities=disc) for a in ("A8", "B2", "C9")}

    def add(date, label, name, model=None, dur=0, sig=None, write=True, q=None, dead=(), gap=None, burst=None):
        sid = f"{date}__{label}__{name}"
        e = dict(id=sid, date=date, label=label, folder_class=label, model=model, role="main", duration_s=dur,
                 arrays=["A8", "B2", "C9"], qc=q or qc())
        index.append(e)
        if not write:
            return
        os.makedirs(os.path.join(cache, sid), exist_ok=True)
        n = int(dur * FS)
        t = np.arange(n) / FS
        for arr in e["arrays"]:
            x = rng.normal(0, 100, (n, 9)).astype(np.float32)
            x[:, 0] *= 0.3
            if sig:
                f0, amp = sig
                s = sum(amp * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28)) / k for k in range(1, 6))
                x += s[:, None]
            if burst:
                t0, t1, f0, amp = burst
                m = (t >= t0) & (t < t1)
                x[m] += (amp * np.sin(2 * np.pi * f0 * t[m]))[:, None]
            x = np.round(x)
            if arr in dead:
                x[:] = 0
            if gap:
                x[int(gap[0] * FS):int(gap[1] * FS)] = 0
            np.save(os.path.join(cache, sid, f"{arr}.npy"), x.astype(np.float16))

    # training drones (phantom; not loaded) and training backgrounds; val picks = sorted ids [1::4]
    for i in range(4):
        add("20261205_line", "drone", f"ph{i}", "phantom", 30, write=False)
    for i in range(4):
        add("20261205_line", "background", f"b{i}", dur=20, write=(i == 1))         # val pick idx 1
    for i in range(3):
        add("20261206_line", "background", f"b{i}", dur=20, write=(i == 1),         # val pick idx 5: steady tone
            sig=(327.0, 35.0) if i == 1 else None)
    for i in range(3):
        add("20261208_line", "background", f"b{i}", dur=20, write=(i == 2))         # val pick idx 9
    # test: chinese drones + 20261204 backgrounds
    add("20261111_line", "drone", "cn_strong", "chinese", 20, sig=(150.0, 100.0))
    add("20261111_line", "drone", "cn_weak", "chinese", 20, sig=(170.0, 25.0), dead=("C9",))
    add("20261111_line", "drone", "cn_gap", "chinese", 20, sig=(150.0, 100.0), gap=(0.0, 6.0))
    add("20261204_line", "background", "bg_long", dur=40)
    add("20261204_line", "background", "bg_mid", dur=30, burst=(10.0, 14.0, 900.0, 100.0))
    add("20261204_line", "background", "bg_short", dur=20)
    # fault sessions (data.is_faulty): heavy discontinuities / packet loss
    add("20261204_line", "background", "bg_fault", dur=20, q=qc(disc=50))
    add("20261111_line", "drone", "cn_fault", "chinese", 20, sig=(150.0, 100.0), q=qc(missing=4000))
    json.dump(index, open(os.path.join(cache, "index.json"), "w"), indent=1)
    return cache


def _write_artifacts(root, cache):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from skyear.features import BASE, FeatureExtractor
    from tree_head import BANDS, handcrafted, names_for
    paths = []
    for s in range(2):
        torch.manual_seed(s)
        m = DroneNet(feat_kw=dict(BASE), width=8)
        p = os.path.join(root, f"cnn_s{s}.pt")
        torch.save(dict(model=m.state_dict(), feat_kw=dict(BASE), width=8, args=dict(fold="phantom_to_chinese"), step=0), p)
        paths.append(p)
    fe = FeatureExtractor(**BASE)
    x = torch.from_numpy(np.load(os.path.join(cache, "20261204_line__background__bg_long", "A8.npy"))).T.float()
    d = torch.from_numpy(np.load(os.path.join(cache, "20261111_line__drone__cn_strong", "A8.npy"))).T.float()
    Xw = torch.stack([x[:, s:s + 32000] for s in range(0, 8 * 32000, 16000)] +
                     [d[:, s:s + 32000] for s in range(0, 8 * 16000, 16000)])
    F_ = handcrafted(fe, Xw, BANDS).numpy()
    y = np.r_[np.zeros(16), np.ones(8)]
    clf = HistGradientBoostingClassifier(max_iter=20, min_samples_leaf=2).fit(F_, y)
    tp = os.path.join(root, "tree.pkl")
    pickle.dump(dict(clf=clf, feature_names=names_for(BANDS), params={}, feat_kw=dict(BASE), bands=BANDS), open(tp, "wb"))
    return paths, tp


def selftest():
    import shutil
    root = SELFTEST_DIR
    assert root.startswith("/tmp/claude-1000/s/288187875094/scratchpad/")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    torch.set_num_threads(4)
    ok = []

    def check(cond, msg):
        print(("PASS " if cond else "FAIL ") + msg, flush=True)
        ok.append(bool(cond))

    # 1. alarm logic
    f = np.array([1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], float)
    b = np.zeros(len(f), bool)
    b[2] = True
    al, on = alarm_track(f, b, 0.5, 3, 5)
    check(al.tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0], f"M-of-N with BLIND clearing history: {al.astype(int).tolist()}")
    check(int(on.sum()) == 1 and on[5], "single alarm onset at the third post-blind vote")
    al2, _ = alarm_track(f, np.zeros(len(f), bool), 0.5, 3, 5)
    check(al2[3] and not al[3], "without the blind step the alarm would have come earlier")

    # 2. synthetic cache, stub detector (known physics): threshold / timing logic
    cache = _make_cache(root)
    a = build_parser().parse_args(["--cache", cache, "--fold", "phantom_to_chinese", "--out", os.path.join(root, "x.json")])
    out = evaluate(a, _tone_stub, "cpu", log=lambda *_: None)
    json.dump(out, open(os.path.join(root, "stub_eval.json"), "w"), indent=1)
    vd = {v["id"].split("__")[0]: v for v in out["validation_background_sessions"]}
    check(len(vd) == 3, f"3 validation backgrounds: {sorted(vd)}")
    check(vd["20261206_line"]["median_logit"] > vd["20261205_line"]["median_logit"] + 3,
          f"tonal Dec-6-like val bg median {vd['20261206_line']['median_logit']:.2f} vs "
          f"{vd['20261205_line']['median_logit']:.2f}")
    check(any("inflates the pooled threshold" in w for w in out["warnings"]), "warning for the tonal val background")
    tp = out["thresholds"]["pooled_val"]["thr_logit"]
    ts = out["thresholds"]["site_separate_clip"]["20261204_line"]
    check(ts["calib_session"].endswith("bg_long"), f"site clip = longest background: {ts['calib_session']}")
    check(tp > ts["thr_logit"], f"pooled thr {tp:.2f} inflated vs site thr {ts['thr_logit']:.2f}")
    site = out["results"]["site_separate_clip"]["20261204_line"]
    sids = {r["id"] for r in site["sessions"]}
    check(ts["calib_session"] not in sids, "calibration clip never scored under its own threshold")
    pv = {r["id"].split("__")[-1]: r for r in out["results"]["pooled_val"]["sessions"]}
    st = {r["id"].split("__")[-1]: r for r in site["sessions"]}
    check("bg_long" in pv, "calibration clip IS scored under pooled_val")
    check(not any("fault" in r["id"] for blk in [out["results"]["pooled_val"]] + list(out["results"]["site_separate_clip"].values())
                  for r in blk["sessions"]), "fault sessions absent from main results")
    check(not any("fault" in i for i in out["split"]["test"] + out["split"]["val_background"]),
          "fault absent from test/val ids")
    check(st["cn_strong"]["detected"] and st["cn_strong"]["time_to_first_alarm_s"] == 3.0,
          f"strong drone alarm at 3rd window: t_first {st['cn_strong']['time_to_first_alarm_s']} s (expect 1.0+2.0)")
    check(st["cn_gap"]["time_to_first_alarm_s"] == 9.0,
          f"drone behind a 6 s zero gap: t_first {st['cn_gap']['time_to_first_alarm_s']} s (expect 7.0+2.0)")
    check(st["cn_weak"]["detected"] and not pv["cn_weak"]["detected"],
          "weak drone detected with the site clip, missed with the inflated pooled threshold")
    check(abs(st["cn_weak"]["arrays_alive_frac"] - 2 / 3) < 1e-3 and st["cn_weak"]["per_array_alive_frac"]["C9"] == 0,
          f"dead C9 -> arrays_alive_frac {st['cn_weak']['arrays_alive_frac']}")
    check(st["bg_mid"]["alarm_onsets"] >= 1 and st["bg_mid"]["onsets_per_hour"] > 0, "background tone burst gives an onset")
    sm = site["summary"]
    check(sm["drones"]["weakest_drone_group"]["drone_model"] == "chinese" and sm["drones"]["n_sessions"] == 3,
          "summary per drone model / weakest group")
    fs = out["fault_sessions"]["results"]
    check({r["id"].split("__")[-1] for r in fs["pooled_val"]["sessions"]} == {"bg_fault", "cn_fault"} and
          all(r["kind"] == "fault_test" for r in fs["pooled_val"]["sessions"]), "fault sessions reported separately as fault_test")
    check(fs["pooled_val"]["sessions"][0]["packet_loss_pct"] is not None, "packet loss % reported")
    check("ONLY a comparison metric" in out["roc_comparison"]["note"] and ROC_NOTE in out["notes"], "ROC note present")

    # 3. full CLI path with real DroneNet checkpoints + tree on CPU
    cnn, tree = _write_artifacts(root, cache)
    try:
        main(["--cache", cache, "--fold", "phantom_to_chinese", "--model", *cnn, "--tree", os.path.join(root, "missing.pkl"),
              "--out", os.path.join(root, "never.json")])
        check(False, "missing tree must exit")
    except SystemExit as ex:
        check(ex.code not in (0, None) and not os.path.exists(os.path.join(root, "never.json")), f"missing tree exits: {ex.code}")
    try:
        main(["--cache", cache, "--fold", "chinese_to_phantom", "--model", *cnn, "--out", os.path.join(root, "never.json")])
        check(False, "fold mismatch must exit")
    except SystemExit as ex:
        check(ex.code not in (0, None), "checkpoint of another fold exits")
    t0 = time.time()
    outp = os.path.join(root, "cli_eval.json")
    res = main(["--cache", cache, "--fold", "phantom_to_chinese", "--model", *cnn, "--tree", tree, "--out", outp])
    js = json.load(open(outp))  # strict JSON (NaN replaced by null)
    check(set(js) >= {"meta", "notes", "split", "validation_background_sessions", "thresholds", "results",
                      "roc_comparison", "fault_sessions", "warnings"}, f"CLI JSON keys, {time.time() - t0:.0f}s on CPU")
    check(js["meta"]["tree"] is not None and len(js["meta"]["models"]) == 2, "ensemble of 2 CNNs + tree recorded")
    check(res["thresholds"]["pooled_val"]["thr_logit"] is not None, "pooled threshold from real models")
    print(f"selftest: {sum(ok)}/{len(ok)} checks passed; outputs in {root}")
    if not all(ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
