"""Paired training mixtures from existing data only. No public drone clips in training."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from skyear.synth import REALISM, synth_mono, render_array
from skyear.noise import DIFFUSE
from skyear.presence import WIN, extract

OUT = Path("runs/supervisor")
CACHE = Path("features/cache")
RENDER = dict(REALISM, alt_m=(0.25, 5.0))
BANK = Path("data_noise/esc50/noise_bank.npz")


def init():
    global clips, cats, ids, backgrounds
    torch.set_num_threads(1)
    with np.load(BANK) as f:
        clips, cats = f["clips"], f["cats"]
        ids = np.flatnonzero(f["folds"] < 5)
    entries = json.loads((CACHE / "index.json").read_text())
    # These three sessions belong to the training intersection of both real-model folds.
    backgrounds = {e["id"]: [np.load(CACHE/e["id"]/(a+".npy"), mmap_mode="r") for a in e["arrays"]]
                   for e in entries if e["date"] == "20261205_line" and e["label"] == "background"
                   and int(e["id"].split("__")[-1][:4]) in (2, 4, 6)}
    assert len(backgrounds) == 3


def crop(x, rng):
    start = rng.integers(0, len(x) - WIN + 1)
    return x[start:start + WIN].astype(np.float32)


def mix_noise(indices, rng):
    raw = np.stack([crop(clips[i], rng) for i in indices])
    noise = render_array(torch.from_numpy(raw), max_dist_m=120., realism=RENDER).numpy()
    for j, i in enumerate(indices):
        if cats[i] in DIFFUSE:
            m = np.stack([crop(clips[i], rng) for _ in range(8)])
            noise[j, 1:] = m
            noise[j, 0] = m.mean(0) * (8 / 128)**.5
    return noise.transpose(0, 2, 1)


def scale(x):
    return np.sqrt((x[:, :, 1:] ** 2).mean((1, 2), keepdims=True)).clip(min=1e-6)


def paired(batch):
    seed = 65000 + batch
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    indices = ids[batch * 16:batch * 16 + 16]
    n = len(indices)
    names = rng.choice(list(backgrounds), n)
    x = np.stack([crop(backgrounds[name][rng.integers(3)], rng) for name in names])
    x /= scale(x)
    noise = mix_noise(indices, rng)
    x += noise / scale(noise) * (10 ** (rng.uniform(-10, 15, (n, 1, 1)) / 20))
    drone, meta = synth_mono(n, WIN, seed=seed)
    signal = render_array(drone, max_dist_m=200., realism=RENDER).numpy().transpose(0, 2, 1)
    # Identical environmental sounds in each pair prevent a recording-source label shortcut.
    snr = rng.uniform(-12, 15, n)
    y = x + signal * scale(x) * (10 ** (snr[:, None, None] / 20))
    features = np.stack([extract(100 * z)[0][0] for z in [*x, *y]])
    return features, np.repeat([0, 1], n), np.tile(names, 2), indices, meta["cls"], snr


if __name__ == "__main__":
    with np.load(BANK) as bank:
        n = int((bank["folds"] < 5).sum())
    with ProcessPoolExecutor(max_workers=4, initializer=init) as pool:
        rows = []
        for i, row in enumerate(pool.map(paired, range((n + 15) // 16))):
            rows.append(row)
            if i % 10 == 0:
                print(i, "batches", flush=True)
    np.savez(OUT/"paired.npz", **{k: np.concatenate(v) for k, v in zip(
             ["feat", "label", "background", "noise_index", "synthetic_class", "snr_db"], zip(*rows))})
    print(n, "paired examples")
