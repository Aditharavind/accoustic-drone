"""Decode all .pkt files once into a compact training cache + per-file QC.

Per session and array we keep 9 channels (float16, 16 kHz):
  ch0    = mean of all 128 mics (a broadside sum beam: wind/self-noise that is
           incoherent across mics drops by up to ~21 dB, acoustic sources stay)
  ch1..8 = 8 single mics spread over the array (for spatial-coherence features)
Usage: python build_cache.py --data DATA_ROOT --out CACHE_DIR [--workers 12]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skyear.data import build_index  # noqa: E402
from skyear.pkt import N_MIC, read_pkt  # noqa: E402

MICS = [0, 18, 36, 54, 73, 91, 109, 127]


def one(job):
    sid, arr, path, out_dir = job
    dst = os.path.join(out_dir, sid, f"{arr}.npy")
    qc_path = os.path.join(out_dir, sid, f"{arr}.qc.json")
    if os.path.exists(dst) and os.path.exists(qc_path):
        return sid, arr, json.load(open(qc_path))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    x, info = read_pkt(path)
    std = x.std(axis=0)
    info.update(
        samples=int(len(x)),
        seconds=round(len(x) / 16000, 2),
        dead_mics=[int(i) for i in np.where(std < 1.0)[0]],
        clip_frac=float((np.abs(x.astype(np.int32)) >= 32767).mean()),
        rms_median=float(np.median(std)),
    )
    s = np.empty(len(x), np.float32)
    step = 160000
    for i in range(0, len(x), step):
        s[i:i + step] = x[i:i + step].astype(np.float32).mean(axis=1)
    out = np.concatenate([s[:, None], x[:, MICS].astype(np.float32)], axis=1).astype(np.float16)
    np.save(dst + ".tmp.npy", out)
    os.replace(dst + ".tmp.npy", dst)
    json.dump(info, open(qc_path, "w"), indent=1)
    return sid, arr, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    idx = build_index(a.data)
    jobs, incomplete = [], []
    for e in idx:
        for arr, p in e["files"].items():
            want = e["packets"].get(arr)
            if want and os.path.getsize(p) < want * 1048:  # still transferring / truncated
                incomplete.append(f"{e['id']}/{arr}")
                continue
            jobs.append((e["id"], arr, p, a.out))
    print(f"{len(idx)} sessions, {len(jobs)} complete files, {len(incomplete)} incomplete (skipped)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    qc = {}
    with Pool(a.workers) as pool:
        for sid, arr, info in pool.imap_unordered(one, jobs):
            qc.setdefault(sid, {})[arr] = info
            print(f"{sid} {arr}: {info['seconds']} s, missing pkts {info['missing']}, "
                  f"bad sync {info['bad_sync']}, dead mics {len(info['dead_mics'])}, clip {info['clip_frac']:.2e}", flush=True)
    for e in idx:
        e["qc"] = qc.get(e["id"], {})
    json.dump(idx, open(os.path.join(a.out, "index.json"), "w"), indent=1)
    print("wrote", os.path.join(a.out, "index.json"))


if __name__ == "__main__":
    main()
