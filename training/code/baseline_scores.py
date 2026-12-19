"""Cache V3 scores on validation background and test recordings for fair comparisons."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from skyear.data import make_split
from skyear.model import DroneNet

ROOT = Path("features/cache")
OUT = Path("runs/supervisor")


def init(run):
    global model
    torch.set_num_threads(1)
    ck = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    model = DroneNet(feat_kw=ck["feat_kw"], width=ck.get("width", 32)).eval()
    model.load_state_dict(ck["model"])
    model.to(memory_format=torch.channels_last)
    assert ck["args"]["val"] and ck["args"]["win_s"] == 2 and ck["args"]["hop_s"] == .5


@torch.inference_mode()
def score(job):
    sid, arr = job
    x = torch.from_numpy(np.load(ROOT / sid / (arr + ".npy"))).T.contiguous()
    w = x.unfold(1, 32000, 8000).permute(1, 0, 2)
    return sid, arr, torch.cat([model(b.float()) for b in w.split(12)]).numpy()


def evaluate_run(run, dst, workers=8):
    idx = json.loads((ROOT / "index.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    info = json.loads((run / "metrics.json").read_text())
    split = make_split(idx, info["fold"], val=True)
    for key in ("test", "train", "val"):
        if key + "_sessions" in info:
            if set(info[key+"_sessions"]) != {e["id"] for e in split[key]}:
                raise ValueError(f"{key} split mismatch in {run}")
    entries = [e for e in split["val"] if e["label"] == "background"] + split["test"]
    jobs = [(e["id"], a) for e in sorted(entries, key=lambda x: -x["duration_s"]) for a in e["arrays"]]
    raw, scores = {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(run,)) as pool:
        for sid, arr, values in pool.map(score, jobs):
            raw[sid, arr] = values
            print(run.name, sid, arr, len(values), flush=True)
    for e in entries:
        arrays = [raw[e["id"], a] for a in e["arrays"]]
        length = min(map(len, arrays))
        scores[e["id"]] = np.stack([a[:length] for a in arrays], axis=1)
    np.savez(dst, **scores)


if __name__ == "__main__":
    for prefix in ("c2p", "p2c"):
        evaluate_run(Path("runs") / (prefix + "_syn_s0"), OUT / (prefix + "_v3.npz"))
