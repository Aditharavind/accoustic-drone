"""Train + evaluate DroneNet on the SkyEar360 cache.

python train.py --cache CACHE --fold phantom_to_chinese --out runs/x
folds: phantom_to_chinese | chinese_to_phantom  (generalisation to an unseen drone model)
       all                                    (final model, no held-out test)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skyear import augment as A  # noqa: E402
from skyear.data import make_split  # noqa: E402
from skyear.features import physics_score  # noqa: E402
from skyear.model import DroneNet  # noqa: E402

FS = 16000


def load_sessions(entries, cache, dev):
    data = {}
    for e in entries:
        for arr in e["arrays"]:
            p = os.path.join(cache, e["id"], f"{arr}.npy")
            if os.path.exists(p):
                # kept in host RAM (pinned); only batches go to the GPU, which is shared with other jobs
                x = torch.from_numpy(np.load(p)).T.contiguous()  # [9, T] fp16
                x = x.pin_memory() if dev == "cuda" else x
                data[(e["id"], arr)] = x
    return data


class Sampler:
    def __init__(self, data, entries, label, dev="cpu"):
        self.dev = dev
        ids = {e["id"] for e in entries if e["label"] == label}
        self.keys = [k for k in data if k[0] in ids]
        self.data = data
        lens = np.array([data[k].shape[1] for k in self.keys], float)
        self.p = lens / lens.sum()

    def draw(self, n, length):
        out = []
        for i in np.random.choice(len(self.keys), n, p=self.p):
            x = self.data[self.keys[i]]
            s = np.random.randint(0, x.shape[1] - length)
            out.append(x[:, s:s + length])
        return torch.stack(out).to(self.dev, non_blocking=True).float()


def make_batch(pos, neg, bs, win, cfg, synth=None, noise=None):
    """Half drone, half background. Everything a field sensor sees is simulated here.
    Positives: real drones (new RPM, further away, other background) and/or synthetic
    market drones (skyear.synth) at random SNR in real background."""
    n = bs // 2
    dev = neg.dev
    n_syn = int(round(n * cfg.get("p_synth", 0.0))) if synth is not None else 0
    if pos is None or not pos.keys:
        n_syn = n
    n_real = n - n_syn
    parts = []
    if n_real > 0:
        src_len = int(win * 1.3)
        d = pos.draw(n_real, src_len)
        fac = torch.empty(n_real, device=dev).uniform_(*cfg["rpm"])
        d = A.rpm_shift(d, fac, win)
        ext = torch.empty(n_real, device=dev).uniform_(0, cfg["max_extra_db"])
        ext = ext * (torch.rand(n_real, device=dev) < cfg["p_range"]).float()
        d = A.range_atten(d, ext)
        b1 = neg.draw(n_real, win)
        mixg = torch.pow(10.0, torch.empty(n_real, 1, 1, device=dev).uniform_(-10, 6) / 20)
        mixg = mixg * (torch.rand(n_real, 1, 1, device=dev) < cfg["p_mix"]).float()
        parts.append(d + b1 * mixg)
    if n_syn > 0:
        s_ = synth.draw(n_syn, win)
        b1 = neg.draw(n_syn, win)
        snr = torch.empty(n_syn, device=dev).uniform_(*cfg.get("synth_snr_db", (-20.0, 15.0)))
        parts.append(b1 + s_ * (A.rms(b1) * torch.pow(10.0, snr / 20))[:, None, None])
    xp = torch.cat(parts)
    # --- negatives: background + another background (+ mains hum, a classic false-alarm source)
    b2 = neg.draw(n, win)
    b3 = neg.draw(n, win)
    g3 = torch.pow(10.0, torch.empty(n, 1, 1, device=dev).uniform_(-10, 6) / 20)
    g3 = g3 * (torch.rand(n, 1, 1, device=dev) < cfg["p_mix"]).float()
    xn = b2 + b3 * g3
    if cfg.get("p_hum", 0) > 0:
        from skyear.synth import mains_hum
        hsel = torch.nonzero(torch.rand(n) < cfg["p_hum"]).flatten()
        if len(hsel):
            h = mains_hum(len(hsel), win, dev, realism=cfg.get("render", "v4"))
            hdb = torch.empty(len(hsel), device=dev).uniform_(-15, 10)
            xn[hsel] = xn[hsel] + h * (A.rms(xn[hsel]) * torch.pow(10.0, hdb / 20))[:, None, None]
    x = torch.cat([xp, xn])
    y = torch.cat([torch.ones(len(xp)), torch.zeros(n)]).to(x.device)
    # --- external real-world noise (ESC-50, skyear/noise.py) on BOTH classes: other places + false-alarm sources
    if noise is not None and cfg.get("p_ext", 0) > 0:
        sel = torch.nonzero(torch.rand(x.shape[0]) < cfg["p_ext"]).flatten()
        if len(sel):
            e = noise.draw(len(sel), x.shape[2]).to(x.device)
            edb = torch.empty(len(sel), device=x.device).uniform_(*cfg.get("ext_db", (-20.0, 10.0)))
            x[sel] = x[sel] + e * (A.rms(x[sel]) * torch.pow(10.0, edb / 20))[:, None, None]
    # --- shared nuisances on both classes so they carry no label information
    B = x.shape[0]
    use_w = (torch.rand(B, device=x.device) < cfg["p_wind"]).float()
    wdb = torch.empty(B, device=x.device).uniform_(*cfg["wind_db"])
    w = A.wind(B, x.shape[1], x.shape[2], x.device)
    x = x + w * (A.rms(x) * torch.pow(10.0, wdb / 20) * use_w)[:, None, None]
    sn = (torch.rand(B, device=x.device) < 0.5).float() * torch.empty(B, device=x.device).uniform_(0.001, 0.05)
    x = x + torch.randn_like(x) * (A.rms(x) * sn)[:, None, None]
    x = x * torch.pow(10.0, torch.empty(B, 1, 1, device=x.device).uniform_(-12, 12) / 20)
    x = A.mic_dropout(x, 0.1)
    x = A.packet_loss(x, 0.2)
    perm = torch.randperm(B, device=x.device)
    return x[perm], y[perm]


# ---------------------------------------------------------------- evaluation
def windows(x, win, hop):
    T = x.shape[1]
    starts = list(range(0, T - win + 1, hop))
    return starts, torch.stack([x[:, s:s + win] for s in starts]).float() if starts else None


@torch.no_grad()
def score(model, X, bs=256):
    lo, ph = [], []
    for i in range(0, len(X), bs):
        logit, harm = model(X[i:i + bs], return_feats=True)
        lo.append(logit.float().cpu())
        ph.append(physics_score(harm).float().cpu())
    return torch.cat(lo).numpy(), torch.cat(ph).numpy()


def auc(pos, neg):
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort().astype(float) + 1
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def pd_at_fpr(pos, neg, fpr):
    thr = float(np.quantile(neg, 1 - fpr))
    return float((pos > thr).mean()), thr


def m_of_n(flags, m=3, n=5):
    c = np.convolve(flags.astype(int), np.ones(n, int), mode="full")[: len(flags)]
    on = c >= m
    return on, int((on[1:] & ~on[:-1]).sum() + on[:1].sum())


@torch.no_grad()
def evaluate(model, split, data, win, hop, dev, rng):
    model.eval()
    test = split["test"]
    by = {"drone": [], "background": []}
    for e in test:
        for arr in e["arrays"]:
            if (e["id"], arr) in data:
                by[e["label"]].append((e, arr))
    # clean windows, per (session, array)
    S = {}
    for lab, items in by.items():
        for e, arr in items:
            st, X = windows(data[(e["id"], arr)], win, hop)
            if X is None:
                continue
            lo, ph = score(model, X.to(dev))
            S[(e["id"], arr)] = dict(label=lab, logit=lo, phys=ph, X=X)
    res = {}

    def collect(key="logit", fuse=False):
        out = {"drone": [], "background": []}
        sess = {}
        for (sid, arr), v in S.items():
            sess.setdefault((sid, v["label"]), []).append(v[key])
        for (sid, lab), lst in sess.items():
            if fuse:
                n = min(len(a) for a in lst)
                out[lab].append(np.mean([a[:n] for a in lst], 0))
            else:
                out[lab].extend(lst)
        return out

    for name, key, fuse in [("model_per_array", "logit", False), ("model_fused_3arrays", "logit", True),
                            ("physics_only_fused", "phys", True)]:
        c = collect(key, fuse)
        pos, neg = np.concatenate(c["drone"]), np.concatenate(c["background"])
        p1, thr1 = pd_at_fpr(pos, neg, 0.01)
        p01, _ = pd_at_fpr(pos, neg, 0.001)
        r = dict(auc=auc(pos, neg), pd_at_fpr1pct=p1, pd_at_fpr0_1pct=p01, thr_fpr1pct=thr1,
                 n_pos=len(pos), n_neg=len(neg))
        if fuse:
            fa = sum(m_of_n(s > thr1)[1] for s in c["background"])
            hours = len(neg) * hop / FS / 3600
            r["false_alarms_per_hour_3of5"] = fa / max(hours, 1e-9)
            r["bg_hours"] = hours
            r["pd_alarm_3of5"] = float(np.mean(np.concatenate([m_of_n(s > thr1)[0] for s in c["drone"]])))
        res[name] = r

    # condition sweeps (per array): range and wind, drones mixed into held-out background
    bgX = torch.cat([v["X"] for v in S.values() if v["label"] == "background"])
    dX = torch.cat([v["X"] for v in S.values() if v["label"] == "drone"])
    n = min(len(dX), len(bgX), 1500)  # short test backgrounds (e.g. 4 min) bound the sweep size
    di = torch.from_numpy(rng.choice(len(dX), n, replace=False))
    bi = torch.from_numpy(rng.choice(len(bgX), n, replace=False))
    bi2 = torch.from_numpy(rng.permutation(bi.numpy()))  # a different background for each window
    sweeps = {}
    for ext in [0, 10, 20, 30, 40]:
        xp = A.range_atten(dX[di].to(dev), torch.full((n,), float(ext), device=dev)) + bgX[bi].to(dev)
        xn = bgX[bi].to(dev) + bgX[bi2].to(dev)
        lp, _ = score(model, xp)
        ln, _ = score(model, xn)
        p1, _ = pd_at_fpr(lp, ln, 0.01)
        sweeps[f"range_extra_{ext}dB"] = dict(auc=auc(lp, ln), pd_at_fpr1pct=p1,
                                               equiv_range_m_from_10m=round(10 * 10 ** (ext / 20), 1))
    gen = torch.Generator(device=dev).manual_seed(0)
    for wdb in [0, 10, 20]:
        xp = dX[di].to(dev)
        xn = bgX[bi].to(dev)
        wp = A.wind(n, xp.shape[1], xp.shape[2], dev, gen)
        wn = A.wind(n, xn.shape[1], xn.shape[2], dev, gen)
        xp = xp + wp * (A.rms(xp) * 10 ** (wdb / 20))[:, None, None]
        xn = xn + wn * (A.rms(xn) * 10 ** (wdb / 20))[:, None, None]
        lp, _ = score(model, xp)
        ln, _ = score(model, xn)
        p1, _ = pd_at_fpr(lp, ln, 0.01)
        sweeps[f"wind_{wdb}dB_above_signal"] = dict(auc=auc(lp, ln), pd_at_fpr1pct=p1)
    res["sweeps"] = sweeps
    for e in split.get("hard", []):
        for arr in e["arrays"]:
            if (e["id"], arr) in data:
                st, X = windows(data[(e["id"], arr)], win, hop)
                lo, _ = score(model, X.to(dev))
                res.setdefault("hard_case_indoor_mean_prob", {})[arr] = float(torch.sigmoid(torch.tensor(lo)).mean())
    model.train()
    return res


def build_val(entries, data, win, hop, n=400, seed=0, render="v4"):
    """Fixed random subset of validation windows (host RAM), built once."""
    rng = np.random.default_rng(seed)
    pos, neg = [], []
    for e in entries:
        for arr in e["arrays"]:
            if (e["id"], arr) in data:
                _, X = windows(data[(e["id"], arr)], win, hop)
                if X is not None:
                    (pos if e["label"] == "drone" else neg).append(X)
    if not neg:
        return None
    N_all = torch.cat(neg)
    if not pos:  # synthetic-only training: validate on held-out synthetic drones in val background
        from skyear.synth import SynthBank
        bank = SynthBank(n, win, device="cuda" if torch.cuda.is_available() else "cpu", seed=10_000 + seed,
                         realism=render)
        S = bank.draw(n, win).cpu()
        Bk = N_all[torch.from_numpy(rng.choice(len(N_all), n))]
        snr = torch.from_numpy(rng.uniform(-15, 10, n)).float()
        pos = [Bk + S * (A.rms(Bk) * 10 ** (snr / 20))[:, None, None]]
    P, N = torch.cat(pos), N_all
    P = P[torch.from_numpy(rng.choice(len(P), min(n, len(P)), replace=False))]
    N = N[torch.from_numpy(rng.choice(len(N), min(n, len(N)), replace=False))]
    return P, N


@torch.no_grad()
def validate(model, val, dev, seed=0):
    """Checkpoint-selection score on held-out *training-model* sessions:
    0.35 AUC clean + 0.30 Pd@1%FPR clean + 0.20 AUC +20 dB range (sim) + 0.15 AUC +20 dB wind (sim)."""
    model.eval()
    P, N = val[0].to(dev), val[1].to(dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    out = {}
    lp, _ = score(model, P)
    ln, _ = score(model, N)
    out["auc_clean"], out["pd1_clean"] = auc(lp, ln), pd_at_fpr(lp, ln, 0.01)[0]
    bi = torch.randint(0, len(N), (len(P),), device=dev, generator=g)
    xp = A.range_atten(P, torch.full((len(P),), 20.0, device=dev)) + N[bi]
    xn = N + N[torch.randperm(len(N), device=dev, generator=g)]
    lp, _ = score(model, xp)
    ln, _ = score(model, xn)
    out["auc_range20"] = auc(lp, ln)
    del xp, xn
    wp = A.wind(len(P), P.shape[1], P.shape[2], dev, g)
    wn = A.wind(len(N), N.shape[1], N.shape[2], dev, g)
    lp, _ = score(model, P + wp * (A.rms(P) * 10.0)[:, None, None])
    ln, _ = score(model, N + wn * (A.rms(N) * 10.0)[:, None, None])
    out["auc_wind20"] = auc(lp, ln)
    # v4 (CONTEXT.md 11 D1): include the low-FPR operating point, not AUC alone
    out["score"] = float(0.35 * out["auc_clean"] + 0.30 * out["pd1_clean"] + 0.20 * out["auc_range20"]
                         + 0.15 * out["auc_wind20"])
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--fold", default="phantom_to_chinese")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--amp", type=int, default=1, help="bf16 autocast on CUDA")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--win_s", type=float, default=2.0)
    ap.add_argument("--hop_s", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val", type=int, default=0, help="hold out training sessions for checkpoint selection")
    ap.add_argument("--no_level", type=int, default=1, help="drop the broadband level channel (site shortcut)")
    ap.add_argument("--feat", default="base", choices=["base", "wide", "wide_v3"],
                    help="wide = market-wide f0 22-1500 Hz, band 20-7000 Hz, robust comb score (v4); wide_v3 = v3 comb score")
    ap.add_argument("--render", default="v4", choices=["v3", "v4"], help="synthetic array rendering (v4 = 128-mic realistic)")
    ap.add_argument("--synth", type=float, default=0.0, help="fraction of positives that are synthetic drones")
    ap.add_argument("--synth_bank", type=int, default=12000)
    ap.add_argument("--p_hum", type=float, default=0.15)
    ap.add_argument("--noise", default=None, help="noise bank .npz (skyear/noise.py, ESC-50 folds 1-4)")
    ap.add_argument("--p_ext", type=float, default=0.5, help="fraction of examples (both classes) with external noise")
    ap.add_argument("--ohem", type=float, default=0.0, help="weight of the hard-negative term (v4: 1.0)")
    ap.add_argument("--ohem_frac", type=float, default=0.1, help="fraction of negatives per batch treated as hard")
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=4, help="early stop after N vals without improvement")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # the server CPU is shared and busy: a few threads per run avoids OpenMP oversubscription
    torch.set_num_threads(int(os.environ.get("TRAIN_THREADS", "6")))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dict(rpm=(0.8, 1.25), max_extra_db=30.0, p_range=0.7, p_mix=0.7, p_wind=0.5, wind_db=(-10.0, 20.0))
    index = json.load(open(os.path.join(a.cache, "index.json")))
    split = make_split(index, a.fold, val=bool(a.val))
    data = load_sessions(split["train"] + split["val"] + split["test"] + split["hard"], a.cache, dev)
    tr_ids = {e["id"] for e in split["train"]}
    pos = Sampler({k: v for k, v in data.items() if k[0] in tr_ids}, split["train"], "drone", dev)
    neg = Sampler({k: v for k, v in data.items() if k[0] in tr_ids}, split["train"], "background", dev)
    win, hop = int(a.win_s * FS), int(a.hop_s * FS)
    print(f"fold {a.fold}: train drone files {len(pos.keys)}, bg files {len(neg.keys)}, "
          f"val sessions {len(split['val'])}, test sessions {len(split['test'])}", flush=True)
    val = build_val(split["val"], data, int(a.win_s * FS), int(a.hop_s * FS), seed=a.seed, render=a.render) \
        if split["val"] else None
    best, best_step, bad, val_curve = -1.0, 0, 0, []
    from skyear.features import BASE, WIDE
    from skyear.features import WIDE_V3
    feat_kw = dict({"wide": WIDE, "wide_v3": WIDE_V3}.get(a.feat, BASE))
    feat_kw["use_level"] = not a.no_level
    cfg["p_synth"], cfg["p_hum"], cfg["render"] = a.synth, a.p_hum, a.render
    synth = None
    if a.synth > 0 or a.fold == "synth_to_real":
        from skyear.synth import SynthBank
        t1 = time.time()
        synth = SynthBank(a.synth_bank, int(a.win_s * FS * 1.3), device=dev, seed=a.seed, realism=a.render)
        from collections import Counter
        print(f"synthetic bank: {a.synth_bank} drones in {time.time() - t1:.0f}s, classes {dict(Counter(synth.meta['cls']))}",
              flush=True)
    noise = None
    if a.noise:
        from skyear.noise import NoiseBank
        noise = NoiseBank(a.noise, device=dev, train=True)
        cfg["p_ext"] = a.p_ext
        print(f"noise bank: {len(noise.clips)} clips, {len(set(noise.cats))} classes, p_ext {a.p_ext}", flush=True)
    model = DroneNet(feat_kw=feat_kw, width=a.width).to(dev)
    amp = bool(a.amp) and dev == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    rng = np.random.default_rng(a.seed)
    log = []
    t0 = time.time()
    for step in range(1, a.steps + 1):
        x, y = make_batch(pos, neg, a.bs, win, cfg, synth, noise)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logit = model(x)
        lo = F.binary_cross_entropy_with_logits(logit.float(), y * 0.96 + 0.02, reduction="none")
        loss = lo.mean()
        if a.ohem > 0:  # online hard-negative mining: extra weight on the highest-scoring backgrounds (FPR tail)
            ln = lo[y < 0.5]
            k = max(1, int(len(ln) * a.ohem_frac))
            loss = loss + a.ohem * ln.topk(k).values.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            acc = ((logit > 0).float() == y).float().mean().item()
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0
            print(f"step {step} loss {loss.item():.4f} acc {acc:.3f} {time.time() - t0:.0f}s gpu_mem {mem:.1f}G", flush=True)
            log.append(dict(step=step, loss=loss.item(), acc=acc))
        if val is not None and (step % a.val_every == 0 or step == a.steps):
            v = validate(model, val, dev, seed=a.seed)
            v["step"] = step
            val_curve.append(v)
            print(f"VAL step {step}: " + " ".join(f"{k} {x:.4f}" for k, x in v.items() if k != "step"), flush=True)
            if v["score"] > best:
                best, best_step, bad = v["score"], step, 0
                torch.save(dict(model=model.state_dict(), cfg=cfg, args=vars(a), width=a.width, feat_kw=feat_kw, step=step, val=v),
                           os.path.join(a.out, "model.pt"))
            else:
                bad += 1
                if bad >= a.patience:
                    print(f"early stop at step {step}; best step {best_step} (val score {best:.4f})", flush=True)
                    break
    torch.save(dict(model=model.state_dict(), cfg=cfg, args=vars(a), width=a.width, feat_kw=feat_kw, step=step),
               os.path.join(a.out, "last.pt"))
    if val is None:
        os.replace(os.path.join(a.out, "last.pt"), os.path.join(a.out, "model.pt"))
        best_step = step
    else:  # evaluate the validation-selected checkpoint, not the last one
        model.load_state_dict(torch.load(os.path.join(a.out, "model.pt"), map_location=dev)["model"])
    metrics = dict(fold=a.fold, args=vars(a), aug=cfg, train_log=log, best_step=best_step, val_curve=val_curve,
                   val_sessions=[e["id"] for e in split["val"]],
                   train_sessions=[e["id"] for e in split["train"]], test_sessions=[e["id"] for e in split["test"]])
    if split["test"]:
        metrics["eval"] = evaluate(model, split, data, win, hop, dev, rng)
        print(json.dumps(metrics["eval"], indent=1), flush=True)
    json.dump(metrics, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
