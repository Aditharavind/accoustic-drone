"""Evaluate a saved (validation-selected) checkpoint on its fold's test split, for runs stopped before the end.
Writes metrics.json next to the checkpoint (same format as train.py), parsing the val curve from train.log.

  python eval_ckpt.py --cache features/cache --run runs/p2c_syn_s0
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402
from skyear.data import make_split  # noqa: E402
from skyear.model import DroneNet  # noqa: E402

FS = 16000

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TRAIN_THREADS", "6")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(a.run, "model.pt"), map_location=dev)
    args = ck.get("args", {})
    fold = args.get("fold")
    np.random.seed(args.get("seed", 0))
    torch.manual_seed(args.get("seed", 0))
    model = DroneNet(feat_kw=ck.get("feat_kw"), width=ck.get("width", 32)).to(dev).eval()
    model.load_state_dict(ck["model"])
    index = json.load(open(os.path.join(a.cache, "index.json")))
    split = make_split(index, fold, val=bool(args.get("val", 0)))
    data = T.load_sessions(split["test"] + split["hard"], a.cache, dev)
    win, hop = int(args.get("win_s", 2.0) * FS), int(args.get("hop_s", 0.5) * FS)
    vc = []
    lp = os.path.join(a.run, "train.log")
    if os.path.exists(lp):
        for m in re.finditer(r"VAL step (\d+):.*?score ([0-9.]+)", open(lp).read()):
            vc.append(dict(step=int(m.group(1)), score=float(m.group(2))))
    best = max(vc, key=lambda v: v["score"]) if vc else dict(step=ck.get("step"))
    ev = T.evaluate(model, split, data, win, hop, dev, np.random.default_rng(args.get("seed", 0)))
    metrics = dict(fold=fold, args=args, best_step=best["step"], val_curve=vc, stopped_early_by_operator=True,
                   test_sessions=[e["id"] for e in split["test"]], eval=ev)
    json.dump(metrics, open(os.path.join(a.run, "metrics.json"), "w"), indent=1)
    print(a.run, json.dumps(ev.get("model_fused_3arrays")), flush=True)
