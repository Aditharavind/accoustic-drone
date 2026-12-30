"""Train SkyEar 9.0 LRNet v4 on 12 LAKH (1,200,000) unique domain-randomized windows!

Uses an 80-CPU streaming producer feeding NVIDIA RTX PRO 6000 GPU:
  - 400,000 unique never-repeated matched triples (= 1,200,000 = 12 lakh 2-second windows!)
  - ZERO disk bloat (only a deterministic 6,000-triple / 18,000-window validation cache on disk!)
  - Cosine LR schedule + AdamW + bf16 autocast + EMA weight averaging
  - Multi-task 4-head supervision: [drone, generator, nuisance, far500]
"""
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent))
_V9_APP = _HERE.parent / 'app_v9'
if _V9_APP.exists():
    sys.path.insert(0, str(_V9_APP))

import domain_rand as dr
from lr_net import LRNet, HI_CH, HI_WIDTH, BR_CH, BR_WIDTH, N_OUT

OUT = Path('runs/sky8v2/v9/lr_model')
VAL_CACHE = Path('runs/sky8v2/v9/val_cache_v9.npz')

# 20 macro-epochs x 20,000 unique triples/epoch = 400,000 triples = 1,200,000 (12 LAKH) windows!
N_EPOCHS = int(os.getenv('V9_EPOCHS', '20'))
TRIPLES_PER_EPOCH = int(os.getenv('V9_TRIPLES_PER_EPOCH', '20000'))
N_VAL_TRIPLES = int(os.getenv('V9_VAL_TRIPLES', '6000'))
N_WORKERS = int(os.getenv('V9_WORKERS', '64'))
BATCH_TRIPLES = int(os.getenv('V9_BATCH', '64'))   # 64 triples = 192 windows/step -> 6,240 steps over 12 lakh windows!


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _val_job(i):
    hi, br, meta = dr.make_triple('val', 95000000 + i)
    return hi, br, meta


def _train_chunk(args):
    """Generate a chunk of unique domain-randomized training triples in one worker."""
    base_seed, count = args
    his = np.empty((count, 3, HI_CH, HI_WIDTH), dtype=np.float16)
    brs = np.empty((count, 3, BR_CH, BR_WIDTH), dtype=np.float16)
    flags = np.empty((count, 5), dtype=np.float32)  # [has_gen, has_nuis, is_far500, fixed_lr, bare_site]
    for k in range(count):
        h, b, m = dr.make_triple('train', base_seed + k)
        his[k] = h
        brs[k] = b
        flags[k, 0] = 1.0 if m['has_gen'] else 0.0
        flags[k, 1] = 1.0 if m['has_nuis'] else 0.0
        flags[k, 2] = 1.0 if m['is_far500'] else 0.0
        flags[k, 3] = 1.0 if m['fixed_lr'] else 0.0
        flags[k, 4] = 1.0 if m['bare_site'] else 0.0
    return his, brs, flags


def load_or_build_val():
    if VAL_CACHE.exists():
        print(f'Loading cached validation set: {VAL_CACHE}...', flush=True)
        with np.load(VAL_CACHE, allow_pickle=False) as f:
            return f['hi'], f['br'], json.loads(str(f['meta']))
    print(f'Building deterministic {N_VAL_TRIPLES:,}-triple ({N_VAL_TRIPLES*3:,}-window) validation cache...', flush=True)
    t0 = time.monotonic()
    VAL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    dr.prepare_worker()
    his = np.empty((N_VAL_TRIPLES, 3, HI_CH, HI_WIDTH), dtype=np.float16)
    brs = np.empty((N_VAL_TRIPLES, 3, BR_CH, BR_WIDTH), dtype=np.float16)
    metas = []
    with ProcessPoolExecutor(N_WORKERS, mp_context=mp.get_context('fork')) as pool:
        for i, (h, b, m) in enumerate(pool.map(_val_job, range(N_VAL_TRIPLES), chunksize=16)):
            his[i] = h
            brs[i] = b
            metas.append(m)
            if (i + 1) % 1500 == 0:
                print(f'  val {i+1}/{N_VAL_TRIPLES} ({time.monotonic()-t0:.1f}s)', flush=True)
    tmp = VAL_CACHE.with_suffix('.tmp.npz')
    np.savez(tmp, hi=his, br=brs, meta=json.dumps(metas))
    tmp.replace(VAL_CACHE)
    print(f'Saved {VAL_CACHE} ({VAL_CACHE.stat().st_size/1e6:.1f} MB) in {time.monotonic()-t0:.1f}s', flush=True)
    return his, brs, metas


@torch.inference_mode()
def predict(model, hi_np, br_np, dev, batch=256):
    model.eval()
    outs = []
    n = len(hi_np)
    for i in range(0, n, batch):
        h = torch.from_numpy(hi_np[i:i + batch]).to(dev, non_blocking=True).flatten(0, 1).float()
        b = torch.from_numpy(br_np[i:i + batch]).to(dev, non_blocking=True).flatten(0, 1).float()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            o = model(h, b).float()
        outs.append(o.view(-1, 3, N_OUT).cpu().numpy())
    return np.concatenate(outs, axis=0)


def evaluate(logits, metas):
    # Evaluate drone head (0) and far500 head (3) + combined max/avg
    p_dr = 1.0 / (1.0 + np.exp(-np.clip(logits[:, :, 0], -30, 30)))
    p_fr = 1.0 / (1.0 + np.exp(-np.clip(logits[:, :, 3], -30, 30)))
    thr = float(np.quantile(p_dr[:, 0], 0.99, method='higher'))

    def _auc(pos, neg):
        if len(pos) == 0 or len(neg) == 0:
            return 0.0
        # Exact rank-based AUC
        vals = np.concatenate([pos, neg])
        order = np.argsort(vals, kind='mergesort')
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(vals) + 1)
        r_pos = ranks[:len(pos)].sum()
        return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))

    def _sub(mask, scores=p_dr):
        q = scores[mask]
        return dict(
            n=int(mask.sum()),
            fp_at_1pct=int((q[:, 0] > thr).sum()),
            weak_auc=round(_auc(q[:, 1], q[:, 0]), 4),
            strong_auc=round(_auc(q[:, 2], q[:, 0]), 4),
            weak_cred=int(((q[:, 1] > thr) & (q[:, 0] <= thr)).sum()),
            strong_cred=int(((q[:, 2] > thr) & (q[:, 0] <= thr)).sum()),
        )

    modes = np.array([m['mode'] for m in metas])
    is_far = np.array([m['is_far500'] for m in metas])
    has_gen = np.array([m['has_gen'] for m in metas])
    has_nuis = np.array([m['has_nuis'] for m in metas])
    out = dict(thr=round(thr, 5), overall=_sub(np.ones(len(metas), dtype=bool)))
    for md in dr.MODES:
        m = (modes == md)
        if m.any():
            out[md] = _sub(m)
    out['far500_head_on_far'] = dict(
        weak_auc=round(_auc(p_fr[is_far, 1], p_fr[:, 0]), 4),
        strong_auc=round(_auc(p_fr[is_far, 2], p_fr[:, 0]), 4),
    )
    out['gen_head_auc'] = round(_auc(logits[has_gen, 0, 1], logits[~has_gen, 0, 1]), 4)
    out['nuis_head_auc'] = round(_auc(logits[has_nuis, 0, 2], logits[~has_nuis, 0, 2]), 4)
    return out


def compute_loss(out, flags):
    """Multi-task 4-head loss with pairwise ranking and hard-background discipline."""
    # out: (B, 3, 4), flags: (B, 5) = [has_gen, has_nuis, is_far500, fixed_lr, bare_site]
    yg, yn, yf, yfix, ybare = flags.unbind(1)

    # ---- Head 0: Universal Drone logit ----
    d_bg, d_wk, d_st = out[:, :, 0].unbind(1)
    # Weight hard backgrounds (generators, speech/bikes/chaos, bare roadside) heavily to kill FPs!
    w_bg = 2.2 + 0.7 * yg + 0.6 * yn + 1.2 * ybare
    w_wk = torch.where(yfix > 0.5, torch.full_like(d_wk, 0.55), torch.full_like(d_wk, 0.85))
    cls0 = w_bg * F.softplus(d_bg) + w_wk * F.softplus(-d_wk) + 1.05 * F.softplus(-d_st)
    rank0 = (0.85 * F.softplus(0.75 + d_bg - d_wk)
             + 0.75 * F.softplus(1.15 + d_bg - d_st)
             + 0.25 * F.softplus(0.25 + d_wk - d_st))
    # Extra false-alert barrier on background logits > 0
    fp_pen0 = 0.55 * F.softplus(d_bg + 0.5).pow(2) * (1.0 + 0.5 * yg + 0.5 * yn + 1.0 * ybare)

    # ---- Head 1: Stationary Generator logit ----
    g_pred = out[:, :, 1]
    g_tgt = yg[:, None].expand_as(g_pred)
    loss_gen = F.binary_cross_entropy_with_logits(g_pred, g_tgt, reduction='none').mean(dim=1)

    # ---- Head 2: Noisy-world Nuisance (speech/bikes/cars/urban) logit ----
    n_pred = out[:, :, 2]
    n_tgt = yn[:, None].expand_as(n_pred)
    loss_nuis = F.binary_cross_entropy_with_logits(n_pred, n_tgt, reduction='none').mean(dim=1)

    # ---- Head 3: Far-Field 300-600 m Specialist Drone logit ----
    f_bg, f_wk, f_st = out[:, :, 3].unbind(1)
    # Strict zero on ALL backgrounds; high positive weight on far-field (280-600 m) drones!
    w_fpos = torch.where(yf > 0.5, torch.full_like(f_wk, 1.8), torch.full_like(f_wk, 0.45))
    cls3 = (2.8 + 0.8 * yg + 0.7 * yn + 1.2 * ybare) * F.softplus(f_bg) + w_fpos * (0.75 * F.softplus(-f_wk) + 1.15 * F.softplus(-f_st))
    rank3 = (0.9 * F.softplus(0.85 + f_bg - f_wk) + 0.8 * F.softplus(1.25 + f_bg - f_st)) * (0.5 + 1.0 * yf)
    fp_pen3 = 0.65 * F.softplus(f_bg + 0.6).pow(2)

    return (cls0 + rank0 + fp_pen0 + 0.28 * loss_gen + 0.22 * loss_nuis + 0.60 * (cls3 + rank3 + fp_pen3)).mean()


def main():
    torch.manual_seed(90)
    np.random.seed(90)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUT.mkdir(parents=True, exist_ok=True)
    print(f'SkyEar 9.0 LRNet v4 training on {dev}: {N_EPOCHS} epochs x {TRIPLES_PER_EPOCH:,} triples = '
          f'{N_EPOCHS*TRIPLES_PER_EPOCH:,} triples ({N_EPOCHS*TRIPLES_PER_EPOCH*3:,} unique windows = '
          f'{N_EPOCHS*TRIPLES_PER_EPOCH*3/1e5:.1f} lakh!)', flush=True)

    hi_va, br_va, meta_va = load_or_build_val()

    # Preload LibriSpeech train speech into RAM (~350 MB CoW shared) and fork workers BEFORE CUDA init!
    t_pre = time.monotonic()
    dr.prepare_worker(preload_speech=True)
    print(f'Preloaded train speech & audio banks in {time.monotonic()-t_pre:.1f}s; forking {N_WORKERS} workers before CUDA...', flush=True)
    pool = ProcessPoolExecutor(N_WORKERS, mp_context=mp.get_context('fork'))
    chunk_size = 250  # 20,000 / 250 = 80 chunks
    assert TRIPLES_PER_EPOCH % chunk_size == 0
    n_chunks = TRIPLES_PER_EPOCH // chunk_size

    def submit_epoch(ep_idx):
        base = 900000000 + ep_idx * 1000000
        jobs = [(base + c * chunk_size, chunk_size) for c in range(n_chunks)]
        return [pool.submit(_train_chunk, j) for j in jobs]

    # Immediately start Epoch 0 CPU generation while initializing CUDA model!
    next_futs = submit_epoch(0)

    model = LRNet().to(dev)
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f'LRNet v4 parameters: {n_params:,} | workers={N_WORKERS} | batch={BATCH_TRIPLES} triples', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=2.5e-4)
    total_steps = N_EPOCHS * (TRIPLES_PER_EPOCH // BATCH_TRIPLES)
    warmup_steps = max(50, total_steps // 20)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_score = -1e9
    best_state = None
    best_ep = 0
    best_metrics = None
    history = []
    t_start = time.monotonic()
    global_step = 0

    try:
        for ep in range(1, N_EPOCHS + 1):
            t_ep = time.monotonic()
            # Collect epoch data from CPU workers
            futs = next_futs
            his_l, brs_l, flg_l = [], [], []
            for fut in futs:
                h, b, fl = fut.result()
                his_l.append(h); brs_l.append(b); flg_l.append(fl)
            hi_tr = np.concatenate(his_l, axis=0)
            br_tr = np.concatenate(brs_l, axis=0)
            fl_tr = np.concatenate(flg_l, axis=0)
            t_gen = time.monotonic() - t_ep

            # Immediately kick off NEXT epoch's CPU generation in parallel with GPU training!
            if ep < N_EPOCHS:
                next_futs = submit_epoch(ep)

            # Train on RTX PRO 6000 GPU (2 light passes over fresh 20K triples -> optimal GPU/CPU balance
            # without memorizing since next epoch replaces all 20K triples with brand-new ones!)
            model.train()
            t_gpu0 = time.monotonic()
            ep_loss = 0.0
            n_steps = 0
            perm = np.random.permutation(len(hi_tr))
            for i in range(0, len(hi_tr) - BATCH_TRIPLES + 1, BATCH_TRIPLES):
                ids = perm[i:i + BATCH_TRIPLES]
                h = torch.from_numpy(hi_tr[ids]).to(dev, non_blocking=True).flatten(0, 1).float()
                b = torch.from_numpy(br_tr[ids]).to(dev, non_blocking=True).flatten(0, 1).float()
                fl = torch.from_numpy(fl_tr[ids]).to(dev, non_blocking=True)
                # Mild spectral data augmentation (masking small random frequency slices)
                if np.random.random() < 0.35:
                    f0 = np.random.randint(0, HI_WIDTH - 48)
                    h[:, :, f0:f0 + np.random.randint(8, 48)] *= 0.25
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    out = model(h, b).view(-1, 3, N_OUT)
                    loss = compute_loss(out.float(), fl)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                global_step += 1
                ep_loss += float(loss.item())
                n_steps += 1
                # Update EMA weights (smooth decay 0.992)
                with torch.no_grad():
                    decay = min(0.992, (1.0 + global_step) / (10.0 + global_step))
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(decay).add_(pm, alpha=1.0 - decay)
                    for be, bm in zip(ema.buffers(), model.buffers()):
                        be.copy_(bm)
            t_gpu = time.monotonic() - t_gpu0

            # Validate BOTH live model and EMA (keep better)
            va_raw = predict(model, hi_va, br_va, dev)
            va_ema = predict(ema, hi_va, br_va, dev)
            m_raw = evaluate(va_raw, meta_va)
            m_ema = evaluate(va_ema, meta_va)

            def _score_fn(m):
                return (
                    2.5 * m['far500']['strong_auc'] + 2.0 * m['far500']['weak_auc']
                    + 2.0 * m['far500_head_on_far']['strong_auc'] + 1.5 * m['far500_head_on_far']['weak_auc']
                    + 1.8 * m['generator']['strong_auc'] + 1.4 * m['generator']['weak_auc']
                    + 1.5 * m['speech_crowd']['strong_auc'] + 1.2 * m['speech_crowd']['weak_auc']
                    + 1.5 * m['bikes_cars_road']['strong_auc'] + 1.2 * m['bikes_cars_road']['weak_auc']
                    + 1.5 * m['noisy_chaos']['strong_auc'] + 1.2 * m['noisy_chaos']['weak_auc']
                    + 1.2 * m['urban_real']['strong_auc']
                    - 0.004 * (m['speech_crowd']['fp_at_1pct'] + m['bikes_cars_road']['fp_at_1pct']
                               + m['noisy_chaos']['fp_at_1pct'] + m['generator']['fp_at_1pct'])
                )

            s_raw, s_ema = _score_fn(m_raw), _score_fn(m_ema)
            use_ema = (s_ema >= s_raw)
            cur_s, cur_m = (s_ema, m_ema) if use_ema else (s_raw, m_raw)
            tag = 'EMA' if use_ema else 'RAW'

            win_seen = ep * TRIPLES_PER_EPOCH * 3
            print(
                f'ep {ep:2d}/{N_EPOCHS} ({win_seen/1e5:4.1f}L wins) | loss={ep_loss/max(1,n_steps):.3f} | '
                f'gen={t_gen:.1f}s gpu={t_gpu:.1f}s | {tag} '
                f'ov={cur_m["overall"]["weak_auc"]:.3f}/{cur_m["overall"]["strong_auc"]:.3f} '
                f'far500={cur_m["far500"]["weak_auc"]:.3f}/{cur_m["far500"]["strong_auc"]:.3f} '
                f'farH={cur_m["far500_head_on_far"]["weak_auc"]:.3f}/{cur_m["far500_head_on_far"]["strong_auc"]:.3f} '
                f'gen={cur_m["generator"]["weak_auc"]:.3f}/{cur_m["generator"]["strong_auc"]:.3f} '
                f'spFP={cur_m["speech_crowd"]["fp_at_1pct"]} bkFP={cur_m["bikes_cars_road"]["fp_at_1pct"]} '
                f'chFP={cur_m["noisy_chaos"]["fp_at_1pct"]} | obj={cur_s:.3f}',
                flush=True,
            )
            history.append(dict(epoch=ep, windows=win_seen, tag=tag, obj=round(cur_s, 4), metrics=cur_m))
            if cur_s > best_score:
                best_score = cur_s
                best_ep = ep
                best_metrics = cur_m
                src_m = ema if use_ema else model
                best_state = {k: v.detach().cpu().clone() for k, v in src_m.state_dict().items()}
                torch.save(best_state, OUT / 'lr_net.pt')
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    torch.save(best_state, OUT / 'lr_net.pt')
    sha = digest(OUT / 'lr_net.pt')
    report = dict(
        version='9.0.0',
        total_unique_triples=N_EPOCHS * TRIPLES_PER_EPOCH,
        total_unique_windows=N_EPOCHS * TRIPLES_PER_EPOCH * 3,
        val_triples=N_VAL_TRIPLES,
        params=n_params,
        best_epoch=best_ep,
        best_obj=round(best_score, 4),
        sha256=sha,
        elapsed_s=round(time.monotonic() - t_start, 1),
        best_metrics=best_metrics,
        history=history,
    )
    (OUT / 'metrics.json').write_text(json.dumps(report, indent=2))
    print(f'\nDONE! Saved {OUT}/lr_net.pt (sha256={sha}) best_ep={best_ep} in {time.monotonic()-t_start:.1f}s', flush=True)
    print(json.dumps(best_metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
