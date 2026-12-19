"""Evaluate detectors on the held-out 2026-12-17 field sessions (new site, generator running, hexa + FPV drones).

Thresholds (none of them sees a test session):
  site      99.5th percentile of the fused logit on R001a (first half of the only background; the venue
            calibration step). R001b (second half) is the false-alarm test.
  frontyard the bundled threshold from another site (cross-site, no recalibration), when given.
Usage:
  python eval_1217.py --test_cache features/cache_1217_test --cal_cache features/cache_1217_train \
      --det v3=runs/p2c_syn_s0/model.pt,runs/c2p_syn_s0/model.pt@export_hf/thr_v3.json ... --out reports/eval_1217.json
  a detector spec: name=ckpt1,ckpt2[+tree.pkl][@frontyard_thr.json]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import session_eval as SE  # noqa: E402

FS, WIN, HOP, M, N = 16000, 32000, 8000, 3, 5


def parse(spec):
    name, rest = spec.split("=", 1)
    thr = None
    if "@" in rest:
        rest, thr = rest.split("@", 1)
    tree = None
    if "+" in rest:
        rest, tree = rest.split("+", 1)
    return name, rest.split(","), tree, thr


def stats(e, F, thr):
    fused, blind = F["fused"], F["blind"]
    alarm, onset = SE.alarm_track(fused, blind, thr, M, N)
    obs = ~blind
    k = np.flatnonzero(alarm)
    p = 1 / (1 + np.exp(-fused[obs])) if obs.any() else np.zeros(0)
    r = dict(n_steps=int(len(fused)), blind_steps=int(blind.sum()),
             alarm_steps=int(alarm.sum()), coverage=round(float(alarm.mean()), 4) if len(alarm) else None,
             above_thr=round(float((fused[obs] > thr).mean()), 4) if obs.any() else None,
             median_prob=round(float(np.median(p)), 3) if len(p) else None, onsets=int(onset.sum()),
             alarm_seconds=round(float(alarm.sum()) * HOP / FS, 1))
    if e["label"] == "drone":
        r["detected"] = bool(len(k))
        r["first_alarm_s"] = round(float(k[0] * HOP / FS + WIN / FS), 2) if len(k) else None
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_cache", required=True)
    ap.add_argument("--cal_cache", required=True)
    ap.add_argument("--det", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    test = [e for e in json.load(open(os.path.join(a.test_cache, "index.json"))) if e["role"] == "main"]
    cal = [e for e in json.load(open(os.path.join(a.cal_cache, "index.json"))) if e["label"] == "background"]
    assert not {e["id"] for e in test} & {e["id"] for e in cal}
    out = dict(meta=dict(m=M, n=N, win_s=WIN / FS, hop_s=HOP / FS, calibration=[e["id"] for e in cal],
                         note="site threshold = 99.5th pct of fused logit on the calibration background half; "
                              "test sessions never used for thresholds or training"),
               sessions={e["id"]: dict(label=e["label"], model=e.get("model"), range_m=e.get("range_m"),
                                       height_m=(e.get("truth_xyz") or [None, None, None])[2],
                                       duration_s=e.get("duration_s")) for e in test},
               detectors={})
    for spec in a.det:
        name, models, tree, fy = parse(spec)
        det, info, tinfo = SE.load_detector(models, tree, None, dev, allow_fold_mismatch=True)
        store = {}
        SE.score_entries(cal, a.cal_cache, det, WIN, HOP, a.bs, dev, 0.2, store, log=lambda *x: None)
        SE.score_entries(test, a.test_cache, det, WIN, HOP, a.bs, dev, 0.2, store, log=lambda *x: None)
        cf = np.concatenate([SE.fuse(e, store)["fused"] for e in cal])
        cf = cf[np.isfinite(cf)]
        thr = dict(site=float(np.quantile(cf, 0.995)))
        if fy:
            thr["frontyard"] = float(json.load(open(fy))["thr_logit"])
        res = {}
        for tn, t in thr.items():
            res[tn] = dict(thr_logit=round(t, 3), sessions={e["id"]: stats(e, SE.fuse(e, store), t) for e in test})
        out["detectors"][name] = dict(models=models, tree=tree, results=res, n_cal_windows=int(len(cf)))
        s = res["site"]["sessions"]
        print(name, "site thr %.3f" % thr["site"], " | ".join(
            f"{out['sessions'][i]['model'] or 'bg'}@{out['sessions'][i]['range_m']}: "
            + (f"{'Y' if r.get('detected') else 'n'} {r['coverage']:.2f}" if 'detected' in r else
               f"FA {r['onsets']} on/{r['alarm_seconds']}s") for i, r in s.items()), flush=True)
        del det
        torch.cuda.empty_cache()
    json.dump(out, open(a.out, "w"), indent=1)
    # markdown table
    L = ["| session | model | range m | height m |" + "".join(f" {d} site | {d} frontyard |" for d in out["detectors"]),
         "|---|---|---|---|" + "---|---|" * len(out["detectors"])]
    for sid, s in out["sessions"].items():
        row = f"| {sid.split('__')[-1][:34]} | {s['model'] or 'background'} | {s['range_m'] or '-'} | {s['height_m'] or '-'} |"
        for d in out["detectors"].values():
            for tn in ("site", "frontyard"):
                r = d["results"].get(tn, {}).get("sessions", {}).get(sid)
                if r is None:
                    row += " - |"
                elif "detected" in r:
                    row += f" {'✔' if r['detected'] else '✘'} {100 * r['coverage']:.0f}% (t {r['first_alarm_s'] or '-'}) |"
                else:
                    row += f" {r['onsets']} FA, {r['alarm_seconds']} s |"
        L.append(row)
    open(a.out[:-5] + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
