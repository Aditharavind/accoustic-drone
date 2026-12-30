"""Train compact multi-resolution LRNet on RTX GPU over source-disjoint 400m & generator triples."""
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

ROOT = Path('runs/sky8v2/lr85')
DATA = ROOT / 'data'
OUT = ROOT / 'model'
SHARDS = {'train': 450, 'val': 50}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_split(part):
    his, brs, metas = [], [], []
    for k in range(SHARDS[part]):
        with np.load(DATA / f'{part}_{k:03d}.npz', allow_pickle=False) as f:
            his.append(f['hi'])
            brs.append(f['br'])
            metas.extend(json.loads(str(f['meta'])))
    hi = torch.from_numpy(np.concatenate(his, axis=0))  # (N, 3, 8, 768) fp16
    br = torch.from_numpy(np.concatenate(brs, axis=0))  # (N, 3, 6, 768) fp16
    gen = torch.tensor([1.0 if m['has_gen'] else 0.0 for m in metas], dtype=torch.float32)
    fixed = torch.tensor([1.0 if m['fixed_lr'] else 0.0 for m in metas], dtype=torch.float32)
    dist = torch.tensor([float(m['dist']) for m in metas], dtype=torch.float32)
    return hi, br, gen, fixed, dist, metas


@torch.inference_mode()
def predict(model, hi, br, batch=512):
    model.eval()
    outs = []
    n = hi.size(0)
    for i in range(0, n, batch):
        h = hi[i:i + batch].flatten(0, 1).float()
        b = br[i:i + batch].flatten(0, 1).float()
        outs.append(model(h, b).view(-1, 3, 2))
    return torch.cat(outs, dim=0).cpu().numpy()


def evaluate(logits, metas):
    # logits: (N, 3, 2) -> [:, :, 0] is drone logit, [:, :, 1] is generator logit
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

    is_gen = np.array([m['has_gen'] for m in metas])
    is_lr = np.array([m['fixed_lr'] and m['dist'] >= 350 for m in metas])
    y_gen = np.repeat(is_gen.astype(float), 3)
    gen_auc = float(roc_auc_score(y_gen, logits[:, :, 1].reshape(-1)))
    return dict(
        thr=thr,
        overall=stats(np.ones(len(metas), dtype=bool)),
        generator=stats(is_gen),
        range400=stats(is_lr),
        gen_head_auc=gen_auc,
    )


def main():
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    assert json.loads((DATA / 'COMPLETE').read_text()) == SHARDS
    seed = 2026085
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda':
        torch.set_float32_matmul_precision('high')
        print('GPU:', torch.cuda.get_device_name(), flush=True)

    hi_tr, br_tr, gen_tr, fix_tr, dist_tr, m_tr = load_split('train')
    hi_va, br_va, gen_va, fix_va, dist_va, m_va = load_split('val')
    print(f'Loaded train={len(hi_tr)} val={len(hi_va)} triples in {time.monotonic()-t0:.1f}s', flush=True)

    # Keep fp16 tensors resident on GPU (only ~2.6 GB of 96 GB VRAM!) for blazing speed.
    hi_tr, br_tr = hi_tr.to(dev), br_tr.to(dev)
    gen_tr, fix_tr, dist_tr = gen_tr.to(dev), fix_tr.to(dev), dist_tr.to(dev)
    hi_va, br_va = hi_va.to(dev), br_va.to(dev)

    model = LRNet().to(dev)
    params = sum(p.numel() for p in model.parameters())
    print(f'LRNet parameters: {params:,}', flush=True)

    epochs = 32
    batch = 192
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1.2e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=3.0e-3, epochs=epochs, steps_per_epoch=math.ceil(len(hi_tr) / batch), pct_start=0.12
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
            is_far = (fix_tr[ids] > 0.5) & (dist_tr[ids] >= 300.0)

            # Matched augmentations: identical across all 3 variants in a triple (zero shortcut!).
            # 1. Frequency band masking (SpecAugment)
            mh = (torch.rand(len(ids), 1, 1, 24, device=dev) > 0.06).float().repeat_interleave(32, dim=3)
            mb = (torch.rand(len(ids), 1, 1, 24, device=dev) > 0.06).float().repeat_interleave(32, dim=3)
            h = h * mh
            b = b * mb
            # 2. Small random pitch shift (roll +/- 3 bins on hi_res, +/- 1 on broad) -> breaks frequency memorization!
            shift = int(torch.randint(-3, 4, (1,)).item())
            if shift != 0:
                h = torch.roll(h, shifts=shift, dims=-1)
                if shift > 0:
                    h[..., :shift] = 0.0
                else:
                    h[..., shift:] = 0.0
            # 3. Channel gain/offset & tiny Gaussian noise
            h = h * (1.0 + torch.randn(len(ids), 1, 8, 1, device=dev) * 0.12) + torch.randn(len(ids), 1, 8, 1, device=dev) * 0.04
            b = b * (1.0 + torch.randn(len(ids), 1, 6, 1, device=dev) * 0.12) + torch.randn(len(ids), 1, 6, 1, device=dev) * 0.04
            h = h + torch.randn_like(h) * 0.015
            b = b + torch.randn_like(b) * 0.015

            out = model(h.flatten(0, 1), b.flatten(0, 1)).view(-1, 3, 2)
            d_bg, d_wk, d_st = out[:, :, 0].unbind(1)

            # Downweight extreme 400-500m +20dB faint examples slightly in BCE (keep full ranking loss!)
            w_wk = torch.where(is_far, torch.full_like(d_wk, 0.35), torch.full_like(d_wk, 0.75))
            # Extra penalty on generator-background false positives
            w_bg = torch.where(yg > 0.5, torch.full_like(d_bg, 2.8), torch.full_like(d_bg, 2.1))
            cls = w_bg * F.softplus(d_bg) + w_wk * F.softplus(-d_wk) + 1.0 * F.softplus(-d_st)
            rank = (F.softplus(0.70 + d_bg - d_wk)
                    + 0.65 * F.softplus(1.10 + d_bg - d_st)
                    + 0.25 * F.relu(d_wk - d_st))
            # Auxiliary generator detection loss across all 3 variants
            gen_loss = F.binary_cross_entropy_with_logits(out[:, :, 1], yg[:, None].expand(-1, 3))
            reg = 0.02 * out[:, :, 0].abs().mean(dim=1)
            loss = (cls + 0.70 * rank + reg).mean() + 0.30 * gen_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            losses.append(loss.detach())

        val_logits = predict(model, hi_va, br_va)
        ev = evaluate(val_logits, m_va)
        ov, gn, r4 = ev['overall'], ev['generator'], ev['range400']
        # Selection priority explicitly rewards 400m + generator rejection + overall credited hits!
        priority = (0.25 * ov['faint_auc'] + 0.15 * ov['strong_auc']
                    + 0.25 * r4['faint_auc'] + 0.15 * r4['strong_auc']
                    + 0.20 * (gn['faint_auc'] + gn['strong_auc']) / 2.0
                    + 0.20 * (ov['faint_cred'] + ov['strong_cred']) / (2.0 * ov['n']))
        rec = dict(epoch=ep, loss=float(torch.stack(losses).mean()), priority=float(priority),
                   elapsed=round(time.monotonic() - t0, 1), **ev)
        history.append(rec)
        if priority > best_score:
            best_score = priority
            torch.save(model.state_dict(), OUT / 'best.tmp')
            (OUT / 'best.tmp').replace(OUT / 'best.pt')
        print(f"ep {ep:2d} | loss {rec['loss']:.3f} | ov AUC({ov['faint_auc']:.3f}/{ov['strong_auc']:.3f}) "
              f"gen AUC({gn['faint_auc']:.3f}/{gn['strong_auc']:.3f}, fp={gn['false']}/{gn['n']}) "
              f"400m AUC({r4['faint_auc']:.3f}/{r4['strong_auc']:.3f}, cr={r4['faint_cred']}/{r4['strong_cred']}/{r4['n']}) "
              f"| {rec['elapsed']:.0f}s", flush=True)

    best_rec = max(history, key=lambda r: r['priority'])
    model.load_state_dict(torch.load(OUT / 'best.pt', map_location='cpu', weights_only=True))
    pkg = OUT / 'lr_net.pt'
    torch.save(model.cpu().state_dict(), OUT / 'lr_net.tmp')
    (OUT / 'lr_net.tmp').replace(pkg)
    cfg = dict(version=1, epoch=best_rec['epoch'], params=params, sha256=digest(pkg),
               seed=seed, best_val=best_rec)
    (OUT / 'lr_net.json').write_text(json.dumps(cfg, indent=2, allow_nan=False))
    (OUT / 'history.json').write_text(json.dumps(history, indent=2, allow_nan=False))
    print('SAVED BEST LRNet:', cfg['epoch'], cfg['sha256'], flush=True)


if __name__ == '__main__':
    main()
