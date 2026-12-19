"""Run the detector on a recording folder (A8.pkt, B2.pkt, C9.pkt) and print one JSON
line per 0.5 s update: drone probability (3 arrays fused), alarm (M-of-N), drone count,
fundamentals, and a health state.

  python infer.py --model runs/all_s0/model.pt runs/all_s1/model.pt ... --session DIR [--thr 0.0] > out.jsonl
  python infer.py --model runs/all/model.pt --session BG_DIR --calibrate site_thr.json
      (site calibration: threshold = 99.5th percentile of fused logits on a background
       recording of the deployment site -> controls the false-alarm rate there)
States: OK | DEGRADED (wind / high noise) | BLIND (no data, dead array, clipping)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skyear.harmonic import extract_combs, group_combs  # noqa: E402
from skyear.model import DroneNet  # noqa: E402
from skyear.pkt import read_pkt  # noqa: E402

FS = 16000
MICS = [0, 18, 36, 54, 73, 91, 109, 127]


def load_array(path):
    x, info = read_pkt(path)
    s = x.astype(np.float32).mean(1, keepdims=True)
    return np.concatenate([s, x[:, MICS].astype(np.float32)], 1).T, info, x


def wind_index(x9):
    """Low-frequency (<200 Hz) power ratio single-mic / sum-beam, in dB. Acoustic sources
    are coherent (ratio ~0 dB); wind is incoherent (ratio up to +21 dB for 128 mics)."""
    X = np.fft.rfft(x9 * np.hanning(x9.shape[1]), axis=1)
    f = np.fft.rfftfreq(x9.shape[1], 1 / FS)
    b = (f > 20) & (f < 200)
    p_sum = (np.abs(X[0, b]) ** 2).sum()
    p_mic = (np.abs(X[1:, b]) ** 2).sum(1).mean()
    return float(10 * np.log10(p_mic / max(p_sum, 1e-9)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, nargs="+", help="one or more checkpoints (ensemble = mean logit)")
    ap.add_argument("--session", required=True)
    ap.add_argument("--thr", type=float, default=None, help="fused-logit threshold")
    ap.add_argument("--tree", default=None, help="optional tree.pkl; logit = mean(CNN ensemble, trees)")
    ap.add_argument("--thr_file", default=None)
    ap.add_argument("--calibrate", default=None)
    ap.add_argument("--win_s", type=float, default=2.0)
    ap.add_argument("--hop_s", type=float, default=0.5)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--wind_degraded_db", type=float, default=12.0)
    ap.add_argument("--f0_consensus", type=int, default=0,
                    help="hardened mode: a window counts only if >=2 live arrays agree on the dominant rotor f0 "
                         "(within 4 %%, or an octave); needs >=2 arrays")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = []
    for path in a.model:
        ck = torch.load(path, map_location=dev)
        m = DroneNet(feat_kw=ck.get("feat_kw"), width=ck.get("width", 32)).to(dev).eval()
        m.load_state_dict(ck["model"])
        models.append(m)
    fe = models[0].fe
    tree = None
    if a.tree and not os.path.exists(a.tree):  # CONTEXT.md 12: a missing mandatory artifact invalidates the run
        sys.exit(f"ERROR: tree {a.tree} not found (benchmark invalid; pass no --tree for an explicit CNN-only run)")
    if a.tree and os.path.exists(a.tree):
        import pickle
        from tree_head import TreeModel
        from skyear.features import FeatureExtractor
        tk = pickle.load(open(a.tree, "rb"))
        tree = TreeModel(tk["clf"], FeatureExtractor(**tk.get("feat_kw", {})).to(dev), tk.get("bands"))
    arrays = {}
    for arr in ("A8", "B2", "C9"):
        p = os.path.join(a.session, f"{arr}.pkt")
        if os.path.exists(p):
            x9, info, raw = load_array(p)
            arrays[arr] = dict(x=x9, info=info, dead=int((raw.std(0) < 1).sum()),
                               clip=float((np.abs(raw.astype(np.int32)) >= 32767).mean()))
    if not arrays:
        print(json.dumps(dict(state="BLIND", reason="no array files")))
        return
    win, hop = int(a.win_s * FS), int(a.hop_s * FS)
    T = min(v["x"].shape[1] for v in arrays.values())
    thr = a.thr
    if thr is None and a.thr_file:
        if not os.path.exists(a.thr_file):
            sys.exit(f"ERROR: threshold file {a.thr_file} not found (benchmark invalid; calibrate first)")
        thr = json.load(open(a.thr_file))["thr_logit"]
    if thr is None:
        thr = 0.0
    hist, fused_all = [], []
    alarm_prev = False
    for s in range(0, T - win + 1, hop):
        X = torch.from_numpy(np.stack([v["x"][:, s:s + win] for v in arrays.values()])).float().to(dev)
        with torch.no_grad():
            lt = torch.stack([m(X) for m in models]).mean(0)
            if tree is not None:
                lt = (lt + tree(X)) / 2
            logit = lt.cpu().numpy()
            fx, hx = fe(X)
            W = fx[:, 0].mean(-1).cpu().numpy() * 10
            f0_arr = fe.f0_grid[hx.mean(-1).argmax(-1)].cpu().numpy()  # dominant comb f0 per array
        # CONTEXT.md 12: zero-filled gaps are missing data, not silence -> an array with >20 % zeros in the window
        # is treated as not alive for that window
        alive = [float((v["x"][1:, s:s + win] == 0).mean()) < 0.2 for v in arrays.values()]
        fused = float(np.mean(logit[np.array(alive)])) if any(alive) else float("nan")
        fused_all.append(fused)
        agree = True
        live_f0 = f0_arr[np.array(alive)] if any(alive) else f0_arr[:0]
        if a.f0_consensus and len(live_f0) >= 2:
            agree = False
            for i in range(len(live_f0)):
                for j in range(i + 1, len(live_f0)):
                    r = live_f0[i] / live_f0[j]
                    if any(abs(r / m - 1) < 0.04 for m in (0.5, 1.0, 2.0)):
                        agree = True
        hist.append(bool(fused > thr and agree))
        alarm = sum(hist[-a.n:]) >= a.m
        wi = max(wind_index(v["x"][:, s:s + win]) for v in arrays.values())
        # clipping per window on the 8 raw mic channels (a clipping burst must not blind the whole session)
        clipw = [float((np.abs(v["x"][1:, s:s + win]) >= 32767).mean()) > 0.01 for v in arrays.values()]
        if not any(alive) or all(c for c, al in zip(clipw, alive) if al):
            state = "BLIND"
        elif any(clipw):
            state = "DEGRADED"
        elif wi > a.wind_degraded_db or not all(alive):
            state = "DEGRADED"
        else:
            state = "OK"
        if state == "BLIND":  # CONTEXT.md 12: never alarm while blind; clear the vote history
            alarm = False
            hist.clear()
        drones = []
        if alarm:
            Wm = W[np.array(alive)].mean(0)
            drones = group_combs(extract_combs(Wm, fe.f0_grid.cpu().numpy(), fe.bin_hz, fe.b0))
        msg = dict(t_s=round(s / FS, 2), t_avail_s=round((s + win) / FS, 2), prob=round(float(1 / (1 + np.exp(-fused))), 4) if fused == fused else None,
                   per_array={k: round(float(l), 3) for k, l in zip(arrays, logit)}, alarm=bool(alarm),
                   alarm_onset=bool(alarm and not alarm_prev),
                   drone_count=len(drones) if alarm else 0,
                   drones=[dict(f0_hz=[round(c["f0"], 1) for c in d["combs"]], score_db=round(d["score_db"], 1))
                           for d in drones],
                   state=state, wind_index_db=round(wi, 1),
                   f0_per_array={k: round(float(v), 1) for k, v in zip(arrays, f0_arr)}, f0_agree=bool(agree))
        alarm_prev = alarm
        if not a.calibrate:
            print(json.dumps(msg), flush=True)
    if a.calibrate:
        f = np.array([v for v in fused_all if v == v])
        out = dict(thr_logit=float(np.quantile(f, 0.995)), n_windows=len(f), source=a.session,
                   note="99.5th percentile of fused logits on site background")
        json.dump(out, open(a.calibrate, "w"), indent=1)
        print(json.dumps(out))


if __name__ == "__main__":
    main()
