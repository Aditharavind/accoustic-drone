"""Evaluate an ensemble (mean logit) of several runs of the same fold.
python eval_ensemble.py --cache CACHE --fold phantom_to_chinese --runs runs/p2c_w32_s0 runs/p2c_w32_s1 --out runs/ens_p2c
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402
from skyear.data import make_split  # noqa: E402
from skyear.model import DroneNet  # noqa: E402


class Ensemble(torch.nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, x, return_feats=False):
        outs = [m(x, return_feats=True) for m in self.models]
        logit = torch.stack([o[0] for o in outs]).mean(0)
        return (logit, outs[0][1]) if return_feats else logit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = []
    for r in a.runs:
        ck = torch.load(os.path.join(r, "model.pt"), map_location=dev)
        m = DroneNet(feat_kw=ck.get("feat_kw"), width=ck.get("width", 32)).to(dev).eval()
        m.load_state_dict(ck["model"])
        models.append(m)
    ens = Ensemble(models).eval()
    index = json.load(open(os.path.join(a.cache, "index.json")))
    split = make_split(index, a.fold)
    data = T.load_sessions(split["test"] + split["hard"], a.cache, dev)
    res = T.evaluate(ens, split, data, 32000, 8000, dev, np.random.default_rng(0))
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(fold=a.fold, runs=a.runs, eval=res), open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(json.dumps(res["model_fused_3arrays"], indent=1))


if __name__ == "__main__":
    main()
