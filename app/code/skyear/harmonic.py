"""Multi-drone counting from rotor harmonic combs (model-free, numpy).

1. Find the fundamental f0 whose harmonics carry the most energy above the floor.
2. If it passes the threshold, record it and suppress its harmonics; repeat.
3. Group combs whose f0 lie within `group_ratio` of each other: one multirotor
   produces several close combs (its rotors spin at slightly different RPM;
   the DJI Phantom recording shows 265 Hz and 276 Hz).
Limitation: two drones with nearly equal blade-pass frequency merge into one
group. Separating those needs direction (beamforming over the 3 arrays).
"""
from __future__ import annotations

import numpy as np


def extract_combs(W: np.ndarray, f0_grid: np.ndarray, bin_hz: float, b0: int, n_harm: int = 8,
                  thr_db: float = 8.0, min_harm: int = 3, max_combs: int = 6) -> list[dict]:
    """W: time-averaged whitened spectrum (dB above local floor), bins b0.. ."""
    Wp = np.clip(W, 0, None).astype(float)
    nf = len(Wp)
    idx = np.round(f0_grid[:, None] * np.arange(1, n_harm + 1)[None, :] / bin_hz).astype(int) - b0
    valid = (idx >= 1) & (idx < nf - 1)
    idx_c = np.clip(idx, 1, nf - 2)
    combs = []
    for _ in range(max_combs):
        Wm = np.maximum(np.maximum(Wp[:-2], Wp[1:-1]), Wp[2:])
        Wm = np.concatenate([[Wp[0]], Wm, [Wp[-1]]])
        vals = Wm[idx_c] * valid
        score = vals.sum(1) / np.maximum(valid.sum(1), 1)
        nh = ((vals > 3.0) & valid).sum(1)
        score = np.where(nh >= min_harm, score, 0)
        j = int(score.argmax())
        if score[j] < thr_db:
            break
        combs.append(dict(f0=float(f0_grid[j]), score_db=float(score[j]), n_harm=int(nh[j])))
        for k in idx[j][valid[j]]:
            Wp[max(0, k - 2):k + 3] = 0
    return combs


def group_combs(combs: list[dict], group_ratio: float = 0.06) -> list[dict]:
    drones = []
    for c in sorted(combs, key=lambda c: c["f0"]):
        if drones and c["f0"] / drones[-1]["f0_max"] - 1 < group_ratio:
            d = drones[-1]
            d["combs"].append(c)
            d["f0_max"] = c["f0"]
            d["score_db"] = max(d["score_db"], c["score_db"])
        else:
            drones.append(dict(f0_min=c["f0"], f0_max=c["f0"], score_db=c["score_db"], combs=[c]))
    return drones
