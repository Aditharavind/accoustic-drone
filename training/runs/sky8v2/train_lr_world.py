"""Train Universal Noisy-World LRNet v3 on RTX GPU across 64,000 train + 7,200 val triples.

Combines:
  - lr85/data (36,000 train + 4,000 val): 400 m long-range, generators, basic urban
  - lr86_world/data (28,000 train + 3,200 val): real human speech/crowd, real UrbanSound8K street,
    overlapping bikes/scooters/cars, and simultaneous noisy-area chaos!
"""
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'app'))
from lr_net import LRNet

D1 = Path('runs/sky8v2/lr85/data')
D2 = Path('runs/sky8v2/lr86_world/data')
OUT = Path('runs/sky8v2/lr86_world/model')


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_combined(part):
    his, brs, metas = [], [], []
    for folder, n_shards in ((D1, 450 if part == 'train' else 50),
                             (D2, 350 if part == 'train' else 40)):
        for k in range(n_shards):
            with np.load(folder / f'{part}_{k:03d}.npz', allow_pickle=False) as f:
                his.append(f['hi'])
                brs.append(f['br'])
                ms = json.loads(str(f['meta']))
                for m in ms:
                    if 'mode' not in m:
                        m['mode'] = 'gen_400m'
                metas.extend(ms)
    hi = torch.from_numpy(np.concatenate(his, axis=0))
    br = torch.from_numpy(np.concatenate(brs, axis=0))
    gen = torch.tensor([1.0 if m.get('has_gen') else 0.0 for m in metas], dtype=torch.float32)
    fixed = torch.tensor([1.0 if m.get('fixed_lr') else 0.0 for m in metas], dtype=torch.float32)
    dist = torch.tensor([float(m.get('dist', 100)) for m in metas], dtype=torch.float32)
    hard_bg = torch.tensor([
        1.0 if m.get('mode') in ('speech_crowd', 'bikes_cars', 'urban_real', 'noisy_chaos') else 0.0
        for m in metas
    ], dtype=torch.float32)
    return hi, br, gen, fixed, dist, hard_bg, metas


@torch.inference_mode()
def predict(model, hi, br, batch=512):
    model.eval()
    outs = []
    for i in range(0, hi.size(0), batch):
        h = hi[i:i + batch].flatten(0, 1).float()
        b = br[i:i + batch].flatten(0, 1).float()
        outs.append(model(h, b).view(-1, 3, 2))
    return torch.cat(outs, dim=0).cpu().numpy()


def evaluate(logits, metas):
    p = 1.0 / (1.0 + np.exp(-np.clip(logits[:, :, 0], -30, 30)))
    thr = float(np.quantile(p[:, 0], 0.99, method='higher'))

    def stats(mask):
        q = p[mask]
        y = np.r_[np.zeros(len(q)), np.ones(len(q))]
        return dict(
            n=len(q),
            false=int((q[:, 0] > thr).sum()),
            faint_auc=float(roc_auc_score(y, np.r_[q[:, 0], q[:, 1]])),
            strong_auc=float(roc_auc_score(y, np.r_[q[:, 0], q[:, 2]])),
            faint_cred=int(((q[:, 1] > thr) & (q[:, 0] <= thr)).sum()),
            strong_cred=int(((q[:, 2] > thr) & (q[:, 0] <= thr)).sum()),
        )

    modes = np.array([m['mode'] for m in metas])
    is_gen = np.array([bool(m.get('has_gen')) for m in metas])
    is_lr = np.array([bool(m.get('fixed_lr')) and m.get('dist', 0) >= 350 for m in metas])
    y_gen = np.repeat(is_gen.astype(float), 3)
    return dict(
        thr=thr,
        overall=stats(np.ones(len(metas), dtype=bool)),
        generator=stats(is_gen),
        range400=stats(is_lr),
        speech_crowd=stats(modes == 'speech_crowd'),
        bikes_cars=stats(modes == 'bikes_cars'),
        urban_real=stats(modes == 'urban_real'),
        noisy_chaos=stats(modes == 'noisy_chaos'),
        gen_head_auc=float(roc_auc_score(y_gen, logits[:, :, 1].reshape(-1))),
    )


def main():
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    seed = 2026086
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda':
        torch.set_float32_matmul_precision('high')
        print('GPU:', torch.cuda.get_device_name(), flush=True)

    hi_tr, br_tr, gen_tr, fix_tr, dist_tr, hbg_tr, m_tr = load_combined('train')
    hi_va, br_va, gen_va, fix_va, dist_va, hbg_va, m_va = load_combined('val')
    print(f'Loaded combined train={len(hi_tr)} val={len(hi_va)} triples in {time.monotonic()-t0:.1f}s', flush=True)

    hi_tr, br_tr = hi_tr.to(dev), br_tr.to(dev)
    gen_tr, fix_tr, dist_tr, hbg_tr = gen_tr.to(dev), fix_tr.to(dev), dist_tr.to(dev), hbg_tr.to(dev)
    hi_va, br_va = hi_va.to(dev), br_va.to(dev)

    model = LRNet().to(dev)
    params = sum(p.numel() for p in model.parameters())
    print(f'LRNet v3 parameters: {params:,}', flush=True)

    epochs = 32
    batch = 256
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=3.2e-3, epochs=epochs, steps_per_epoch=math.ceil(len(hi_tr) / batch), pct_start=0.12
    )

    best_score = -1.0
    history = []
    for ep in range(1, epochs + 1):
        torch.manual_seed(seed + ep)
        model.train()
        losses = []
        perm = torch.randperm(len(hi_tr), device=dev)
        for ids in perm.split(batch):
            h = hi_tr[ids].float()
            b = br_tr[ids].float()
            yg = gen_tr[ids]
            yh = hbg_tr[ids]
            is_far = (fix_tr[ids] > 0.5) & (dist_tr[ids] >= 300.0)
            B = len(ids)

            # Matched augmentations across all 3 variants in a triple
            mh = (torch.rand(B, 1, 1, 24, device=dev) > 0.06).float().repeat_interleave(32, dim=3)
            mb = (torch.rand(B, 1, 1, 24, device=dev) > 0.06).float().repeat_interleave(32, dim=3)
            h = h * mh; b = b * mb
            shift = int(torch.randint(-4, 5, (1,)).item())
            if shift != 0:
                h = torch.roll(h, shifts=shift, dims=-1)
                if shift > 0: h[..., :shift] = 0.0
                else: h[..., shift:] = 0.0
            h = h * (1.0 + torch.randn(B, 1, 8, 1, device=dev) * 0.12) + torch.randn(B, 1, 8, 1, device=dev) * 0.04
            b = b * (1.0 + torch.randn(B, 1, 6, 1, device=dev) * 0.12) + torch.randn(B, 1, 6, 1, device=dev) * 0.04
            h = h + torch.randn_like(h) * 0.015
            b = b + torch.randn_like(b) * 0.015

            out = model(h.flatten(0, 1), b.flatten(0, 1)).view(-1, 3, 2)
            d_bg, d_wk, d_st = out[:, :, 0].unbind(1)

            w_wk = torch.where(is_far, torch.full_like(d_wk, 0.35), torch.full_like(d_wk, 0.80))
            # Strong false-positive protection across BOTH generators AND noisy-world backgrounds (speech/bikes/cars/chaos)
            w_bg = torch.where(yg > 0.5, torch.full_like(d_bg, 2.7),
                               torch.where(yh > 0.5, torch.full_like(d_bg, 2.5), torch.full_like(d_bg, 2.1)))
            cls = w_bg * F.softplus(d_bg) + w_wk * F.softplus(-d_wk) + 1.0 * F.softplus(-d_st)
            rank = (F.softplus(0.75 + d_bg - d_wk)
                    + 0.70 * F.softplus(1.15 + d_bg - d_st)
                    + 0.25 * F.relu(d_wk - d_st))
            gen_loss = F.binary_cross_entropy_with_logits(out[:, :, 1], yg[:, None].expand(-1, 3))
            reg = 0.015 * out[:, :, 0].abs().mean(dim=1)
            loss = (cls + 0.75 * rank + reg).mean() + 0.25 * gen_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            losses.append(loss.detach())

        val_logits = predict(model, hi_va, br_va)
        ev = evaluate(val_logits, m_va)
        ov, gn, r4 = ev['overall'], ev['generator'], ev['range400']
        sp, bk, ch = ev['speech_crowd'], ev['bikes_cars'], ev['noisy_chaos']
        # Balanced universal selection priority across ALL real-world environments!
        priority = (
            0.15 * (ov['faint_auc'] + ov['strong_auc']) / 2.0
            + 0.20 * (r4['faint_auc'] + r4['strong_auc']) / 2.0
            + 0.15 * (gn['faint_auc'] + gn['strong_auc']) / 2.0
            + 0.12 * (sp['faint_auc'] + sp['strong_auc']) / 2.0
            + 0.13 * (bk['faint_auc'] + bk['strong_auc']) / 2.0
            + 0.15 * (ch['faint_auc'] + ch['strong_auc']) / 2.0
            + 0.10 * (ov['faint_cred'] + ov['strong_cred']) / (2.0 * ov['n'])
        )
        rec = dict(epoch=ep, loss=float(torch.stack(losses).mean()), priority=float(priority),
                   elapsed=round(time.monotonic() - t0, 1), **ev)
        history.append(rec)
        if priority > best_score:
            best_score = priority
            torch.save(model.state_dict(), OUT / 'best.tmp')
            (OUT / 'best.tmp').replace(OUT / 'best.pt')
        if ep % 4 == 0 or ep == epochs or priority == best_score:
            print(f"ep {ep:2d} | ov({ov['faint_auc']:.3f}/{ov['strong_auc']:.3f}) "
                  f"400m({r4['faint_auc']:.3f}/{r4['strong_auc']:.3f}) gen({gn['faint_auc']:.3f}/{gn['strong_auc']:.3f}) "
                  f"spk({sp['faint_auc']:.3f}/{sp['strong_auc']:.3f},fp={sp['false']}) "
                  f"bike({bk['faint_auc']:.3f}/{bk['strong_auc']:.3f},fp={bk['false']}) "
                  f"chaos({ch['faint_auc']:.3f}/{ch['strong_auc']:.3f},fp={ch['false']}) | {rec['elapsed']:.0f}s", flush=True)

    best_rec = max(history, key=lambda r: r['priority'])
    model.load_state_dict(torch.load(OUT / 'best.pt', map_location='cpu', weights_only=True))
    pkg = OUT / 'lr_net.pt'
    torch.save(model.cpu().state_dict(), OUT / 'lr_net.tmp')
    (OUT / 'lr_net.tmp').replace(pkg)
    cfg = dict(version=3, epoch=best_rec['epoch'], params=params, sha256=digest(pkg),
               seed=seed, best_val=best_rec)
    (OUT / 'lr_net.json').write_text(json.dumps(cfg, indent=2, allow_nan=False))
    (OUT / 'history.json').write_text(json.dumps(history, indent=2, allow_nan=False))
    print('SAVED BEST LRNet v3:', cfg['epoch'], cfg['sha256'], flush=True)


if __name__ == '__main__':
    main()
