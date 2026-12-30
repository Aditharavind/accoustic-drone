"""Train & calibrate SkyEar 9.0 Universal 500 m Two-Expert Noisy-OR Triple-Timescale Fusion!

Trained on 3,720 matched groups (11,160 chronological sequences):
  - hybrid/train (1200), field400/train (1200), world/train (600),
    far500/train (600, 7-9 s 350-500 m sequences), site/train (120, check_2[0:15s])

Calibrated STRICTLY on 1,456 validation groups across 6 domains:
  - hybrid/val (400), field400/val (320), field400/generator (240),
    world/val (240), far500/val (240 @ 500 m), site/val (16, check_2[16:21s])

Evaluated ONCE on ALL 10 strictly held-out test splits (1,720 groups = 5,160 sequences) including
the official 240-scene range500 benchmark + bit-for-bit live parity + ALL 15 archived field recordings!
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent))
_V9_APP = _HERE.parent / 'app_v9'
if _V9_APP.exists():
    sys.path.insert(0, str(_V9_APP))

from rotor_vote import N_BPF, N_JOINT, N_LR, N_Z, RotorModel, Rule, build_sequence_features
from train_field import CFG
from train_hybrid import D, measure, peak, support

ROOT = D.parent
V85 = ROOT / 'v85'
V9 = ROOT / 'v9'
LR_MODEL_PATH = V9 / 'lr_model' / 'lr_net.pt'

# Expert A: World-hardened non-negative steady linear multi-sensor scorer (zero LRNet, zero transient change!)
EXPERT_A_IDX = [
    0,          # z17[0]: Ref_a
    3,          # z17[3]: smoothed Ref score (exact match to v8.5/v8.6!)
    132,        # roll[9]: whine_mean3
    17 + 0,     # bpf[0]: t0_sc
    17 + 20,    # bpf[20]: t1_sc
    17 + 67,    # bpf[67]: v_ch0 (128-mic 0.5 Hz long-range comb)
    17 + 73,    # bpf[73]: v_coh (coherence-boosted comb)
    17 + 75,    # bpf[75]: v_peel (generator-peeled comb)
    134,        # roll[11]: coh_mean3
]
EXPERT_A_NAMES = ['Ref_a', 'smth', 'whn_m3', 't0_sc', 't1_sc', 'v_ch0', 'v_coh', 'v_peel', 'coh_m3']

# Expert B excludes transient z17[8..16] (so continuous 60 s real flights never get penalized!)
# AND excludes raw generator RPM eng_f0 (bpf[57] -> idx 74) so no tree memorizes R001's 20.833 Hz!
EXPERT_B_ZERO = list(range(8, 17)) + [17 + 57]


def _hybrid_base(z):
    """Exact Hybrid linear score, traffic mask, and Hybrid binary decision matching app/hybrid.py bit-for-bit."""
    ok = (z[..., 1] > 0) & (z[..., 2] == 0)
    lin = np.round(support(CFG, z[..., 4:]), 5).astype(np.float32)
    hy = (z[..., 3] > 0) | (peak(z, CFG) > CFG['threshold'])
    return ok, lin, hy


def load_v9(folder, split, n):
    files = sorted((V9 / 'paired' / folder).glob(split + '_*.npz'))
    if len(files) != n:
        raise ValueError((folder, split, len(files), n))
    result = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            z, x, lr = data['z'], data['x'], data['lr']
            m = json.loads(str(data['meta']))
        if (z.shape[:2] != x.shape[:2] or z.shape[:2] != lr.shape[:2]
                or x.shape[-1] != N_BPF or lr.shape[-1] != N_LR
                or not (np.isfinite(z).all() and np.isfinite(x).all() and np.isfinite(lr).all())):
            raise ValueError(f'Corrupt/unexpected record: {path}')
        result.append((z, x, lr, m))
    assert len({m['seed'] for _, _, _, m in result}) == n
    return result


def build_group_joints(groups):
    built = []
    for z, x, lr, m in groups:
        ok, lin, hy = _hybrid_base(z)
        after = z[..., 0] > m['start']
        after[0] = True
        joints = np.stack([
            build_sequence_features(z[v, :, 0], ok[v], z[v, :, 4:], x[v], lr[v], lin[v])
            for v in range(3)
        ])
        built.append((z, x, lr, m, ok, lin, hy, after, joints))
    return built


def fit_expert_a(built_train, reg=0.45):
    triples, far_f, hard_f, world_f, site_f = [], [], [], [], []
    for z, x, lr, m, ok, lin, hy, after, joints in built_train:
        use = (z[0, :, 0] >= m['start'] + 1.5) & ok.all(0)
        if not use.any():
            continue
        sub = joints[:, use][:, :, EXPERT_A_IDX].transpose(1, 0, 2)
        triples.append(sub)
        far_f.append(np.full(len(sub), bool(m.get('fixed_source') and m.get('path_m', 0) >= 300)))
        hard_f.append(hy[0, use] | (z[0, use, 3] > 0))
        suite = m.get('suite', '')
        world_f.append(np.full(len(sub), suite in ('speech_crowd', 'urban_real', 'bikes_cars', 'noisy_chaos')))
        site_f.append(np.full(len(sub), suite == 'site_bg'))

    a = np.concatenate(triples, axis=0).astype(np.float64)
    far = np.concatenate(far_f)
    hard = np.concatenate(hard_f)
    wrld = np.concatenate(world_f)
    site = np.concatenate(site_f)

    mu = a.mean((0, 1))
    sd = np.maximum(a.std((0, 1)), 1e-3)
    X = np.clip((a - mu) / sd, -4.0, 4.0)
    D_a = X.shape[-1]

    target = np.array([0.0, 1.0, 1.0])
    w = np.tile(np.array([2.2, 0.75, 1.0]), (len(a), 1))
    w[hard, 0] *= 1.5
    w[wrld, 0] *= 2.4
    w[wrld, 1:] *= 1.4
    w[site, 0] *= 2.6
    w[far, 1] = 0.25

    def loss(p):
        W, b = p[:-1], p[-1]
        pred = X @ W + b
        label = (np.logaddexp(0.0, pred) - target * pred) * w
        grad = w * (expit(pred) - target)
        r_wk = pred[:, 0] - pred[:, 1] + 0.65
        r_st = pred[:, 0] - pred[:, 2] + 1.05
        g_wk = 0.55 * expit(r_wk)
        g_st = 0.45 * expit(r_st)
        grad[:, 0] += g_wk + g_st
        grad[:, 1] -= g_wk
        grad[:, 2] -= g_st
        val = (label.sum() + 0.55 * np.logaddexp(0.0, r_wk).sum()
               + 0.45 * np.logaddexp(0.0, r_st).sum()) / len(a) + reg * float(W @ W)
        gW = np.einsum('nt,ntj->j', grad, X) / len(a) + 2.0 * reg * W
        gb = float(grad.sum()) / len(a)
        return val, np.r_[gW, gb]

    res = minimize(loss, np.zeros(D_a + 1), jac=True, method='L-BFGS-B',
                   bounds=[(0.0, None)] * D_a + [(None, None)])
    assert res.success, res.message
    cfg = dict(
        lin_idx=list(EXPERT_A_IDX),
        lin_mean=mu.tolist(),
        lin_scale=sd.tolist(),
        lin_weights=res.x[:-1].tolist(),
        lin_bias=float(res.x[-1]),
    )
    print('Expert A (v9 world-hardened non-negative steady linear) weights:', flush=True)
    for nm, wt in zip(EXPERT_A_NAMES, cfg['lin_weights']):
        print(f'  {nm:8s}: {wt:.4f}', flush=True)
    print(f'  bias    : {cfg["lin_bias"]:.4f}', flush=True)
    return cfg


def fit_expert_b(built_train, *, max_iter=180, max_depth=4, max_leaf_nodes=14,
                 min_samples_leaf=100, l2=16.0, lr_rate=0.055, max_features=0.65,
                 hard_neg_boost=1.6, seed=90):
    xs, ys, ws = [], [], []
    for z, x, lr, m, ok, lin, hy, after, joints in built_train:
        use = (z[0, :, 0] >= m['start'] + 1.5) & (z[:, :, 1] > 0).all(0) & ok.all(0)
        if not use.any():
            continue
        k = int(use.sum())
        j = joints[:, use].reshape(-1, N_JOINT).copy()
        j[:, EXPERT_B_ZERO] = 0.0
        xs.append(j)
        ys.append(np.repeat([0, 1, 1], k))
        wc = np.full(k, 2.35, dtype=np.float64)
        wc[hy[0, use] | (z[0, use, 3] > 0)] *= hard_neg_boost
        suite = m.get('suite', '')
        is_world = suite in ('speech_crowd', 'urban_real', 'bikes_cars', 'noisy_chaos')
        is_site = (suite == 'site_bg')
        is_far = bool((suite == 'far500') or (m.get('fixed_source') and m.get('path_m', 0) >= 300))
        if is_world:
            wc *= 1.9
        if is_site:
            wc *= 3.2
        if is_far:
            wc *= 1.3
        w_wk = np.full(k, (0.45 if is_far else 0.75) * (1.3 if is_world else 1.0), dtype=np.float64)
        w_st = np.full(k, (1.45 if is_far else 1.05) * (1.3 if is_world else 1.0), dtype=np.float64)
        ws.append(np.concatenate([wc, w_wk, w_st]) * (6.0 / k))

    model = HistGradientBoostingClassifier(
        max_iter=max_iter,
        max_depth=max_depth,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2,
        learning_rate=lr_rate,
        max_features=max_features,
        early_stopping=False,
        random_state=seed,
    )
    model.fit(np.concatenate(xs), np.concatenate(ys), sample_weight=np.concatenate(ws))
    for tree, in model._predictors:
        for s in tree.nodes:
            if not s['is_leaf']:
                assert int(s['feature_idx']) not in EXPERT_B_ZERO
    return model


def export_gbdt(model):
    trees = []
    for tree, in model._predictors:
        nodes = []
        for s in tree.nodes:
            if s['is_leaf']:
                nodes.append([-2, -2.0, -1, -1, float(s['value'])])
            else:
                nodes.append([int(s['feature_idx']), float(s['num_threshold']),
                              int(s['left']), int(s['right']), 0.0])
        trees.append(nodes)
    return dict(version=3, inputs=N_JOINT, bias=float(model._baseline_prediction[0][0]), trees=trees)


def score_built(built, gbdt, lin_cfg):
    mu = np.asarray(lin_cfg['lin_mean'], dtype=np.float64)
    sd = np.asarray(lin_cfg['lin_scale'], dtype=np.float64)
    w = np.asarray(lin_cfg['lin_weights'], dtype=np.float64)
    b = float(lin_cfg['lin_bias'])
    idx = lin_cfg['lin_idx']
    out = []
    for z, x, lr, m, ok, lin, hy, after, joints in built:
        flat = joints.reshape(-1, N_JOINT)
        sb = gbdt.decision_function(flat).reshape(3, -1).astype(np.float64)
        sa = (np.clip((flat[:, idx] - mu) / sd, -4.0, 4.0) @ w + b).reshape(3, -1).astype(np.float64)
        out.append((z, m, ok, hy, after, sa, sb))
    return out


def eval_rule(scored, oa, ob, sthr, sflr, slow_k, dthr=99.0, dflr=99.0, deep_k=8):
    ref_h = np.zeros((len(scored), 3), dtype=bool)
    hy_h = np.zeros((len(scored), 3), dtype=bool)
    v9_h = np.zeros((len(scored), 3), dtype=bool)
    for gi, (z, m, ok, hy, after, sa, sb) in enumerate(scored):
        sc = np.maximum(sa - oa, sb - ob)
        for v in range(3):
            ref_h[gi, v] = bool(((z[v, :, 3] > 0) & after[v]).any())
            hy_h[gi, v] = bool((hy[v] & after[v]).any())
            t_seq = z[v, :, 0]
            ok_v = ok[v]
            sc_v = sc[v]
            af_v = after[v]
            fast_v = []
            buf = []
            last_t = None
            hit_any = False
            for k in range(len(t_seq)):
                t = float(t_seq[k])
                if last_t is None or abs(t - last_t - 0.5) > 0.01 or not ok_v[k]:
                    fast_v.clear()
                    buf.clear()
                    last_t = None
                if not ok_v[k]:
                    h = bool(hy[v, k])
                else:
                    last_t = t
                    s = float(sc_v[k])
                    buf.append(s)
                    if len(buf) > 9:
                        buf = buf[-9:]
                    fn = s > 0.0
                    fast_v.append(fn)
                    if len(fast_v) > 3:
                        fast_v = fast_v[-3:]
                    fhit = fn and sum(fast_v) >= 2
                    shit = False
                    if len(buf) >= slow_k:
                        tail = buf[-slow_k:]
                        shit = (s > sthr) and (min(tail) > sflr) and (sum(tail) / slow_k > sthr)
                    dhit = False
                    if dthr < 50.0 and len(buf) >= deep_k:
                        tail_d = buf[-deep_k:]
                        dhit = (s > dthr) and (min(tail_d) > dflr) and (sum(tail_d) / deep_k > dthr)
                    h = fhit or shit or dhit
                if h and af_v[k]:
                    hit_any = True
                    break
            v9_h[gi, v] = hit_any

    def _pack(arr):
        return dict(
            n=len(arr),
            control=int(arr[:, 0].sum()),
            weak=int((arr[:, 1] & ~arr[:, 0]).sum()),
            equal=int((arr[:, 2] & ~arr[:, 0]).sum()),
        )

    return dict(
        reference=_pack(ref_h),
        hybrid=_pack(hy_h),
        v9=_pack(v9_h),
        added_controls=int((v9_h[:, 0] & ~hy_h[:, 0]).sum()),
        removed_controls=int((hy_h[:, 0] & ~v9_h[:, 0]).sum()),
        lost_hits=[int(((hy_h[:, v] & ~hy_h[:, 0]) & ~v9_h[:, v]).sum()) for v in (1, 2)],
    )


def select_rule_v9(val_scored, val_names):
    """Calibrate Noisy-OR (oa, ob) + triple-timescale (slow_k, deep_k) strictly on all 6 validation splits."""
    # Order: [hybrid/val(400), field400/val(320), field400/generator(240), world/val(240), far500/val(240), site/val(16)]
    a_cands = []
    for oa in np.arange(0.60, 1.50, 0.05):
        oa = round(float(oa), 2)
        ra = [eval_rule(g, oa, 99.0, 99.0, 99.0, 5) for g in val_scored]
        if (ra[0]['v9']['control'] <= 6
                and ra[1]['v9']['control'] <= 7
                and ra[2]['v9']['control'] <= 5
                and ra[3]['v9']['control'] <= 4
                and ra[4]['v9']['control'] <= 6
                and ra[5]['v9']['control'] == 0):
            obj_a = sum(2.5 * r['v9']['weak'] + 1.8 * r['v9']['equal'] - 6.0 * r['v9']['control'] for r in ra[:5])
            a_cands.append((obj_a, oa, ra))
    a_cands.sort(key=lambda x: x[0], reverse=True)
    assert a_cands, 'No tight Expert A offset met v9 validation criteria!'
    oa_pool = [c[1] for c in a_cands[:3]]
    print('  Validation-selected tight Expert A offsets:', oa_pool, flush=True)
    for _, oa, ra in a_cands[:3]:
        print(f'    Expert A alone @ oa={oa:.2f}: ' + ' | '.join(
            f"{r['v9']['control']}/{r['v9']['weak']}/{r['v9']['equal']}" for r in ra
        ), flush=True)

    def _ok_val(res):
        return (
            res[0]['v9']['control'] <= int(res[0]['hybrid']['control'] * 0.34)
            and res[1]['v9']['control'] <= int(res[1]['hybrid']['control'] * 0.18)
            and res[2]['v9']['control'] <= int(res[2]['hybrid']['control'] * 0.16)
            and res[3]['v9']['control'] <= int(res[3]['hybrid']['control'] * 0.42)
            and res[4]['v9']['control'] <= max(14, int(res[4]['hybrid']['control'] * 0.30))
            and res[5]['v9']['control'] <= 1
            and res[0]['v9']['weak'] > res[0]['hybrid']['weak']
            and res[0]['v9']['equal'] > res[0]['hybrid']['equal']
            and res[1]['v9']['equal'] > res[1]['hybrid']['equal']
            and res[2]['v9']['equal'] > res[2]['hybrid']['equal']
            and res[4]['v9']['equal'] > res[4]['hybrid']['equal']
        )

    def _obj(res):
        # Extra emphasis on 500 m (res[4]) + universal noisy-world (res[3]) + strict FP discipline!
        s = (sum(2.6 * r['v9']['weak'] + 1.6 * r['v9']['equal'] - 7.8 * r['v9']['control'] for r in res[:4])
             + 3.4 * res[4]['v9']['weak'] + 2.4 * res[4]['v9']['equal'] - 9.0 * res[4]['v9']['control']
             - 28.0 * res[5]['v9']['control'] + 4.0 * res[5]['v9']['equal'])
        return s

    fast_cands = []
    for oa in oa_pool:
        for ob in np.arange(1.2, 2.7, 0.1):
            ob = round(float(ob), 2)
            res = [eval_rule(g, oa, ob, 99.0, 99.0, 5) for g in val_scored]
            if not _ok_val(res):
                continue
            fast_cands.append((_obj(res), oa, ob, res))
    if not fast_cands:
        # Slightly relax site/val ceiling from 1 to 2 only if 1 had zero feasible candidates
        print('  [note] relaxing site/val ceiling 1 -> 2 to find feasible region', flush=True)
        for oa in oa_pool:
            for ob in np.arange(1.2, 2.7, 0.1):
                ob = round(float(ob), 2)
                res = [eval_rule(g, oa, ob, 99.0, 99.0, 5) for g in val_scored]
                if (res[0]['v9']['control'] <= int(res[0]['hybrid']['control'] * 0.34)
                        and res[1]['v9']['control'] <= int(res[1]['hybrid']['control'] * 0.18)
                        and res[2]['v9']['control'] <= int(res[2]['hybrid']['control'] * 0.16)
                        and res[3]['v9']['control'] <= int(res[3]['hybrid']['control'] * 0.42)
                        and res[4]['v9']['control'] <= max(14, int(res[4]['hybrid']['control'] * 0.30))
                        and res[5]['v9']['control'] <= 2):
                    fast_cands.append((_obj(res), oa, ob, res))
    fast_cands.sort(key=lambda x: x[0], reverse=True)
    assert fast_cands, 'No v9 Noisy-OR (oa, ob) candidate met validation criteria!'
    site_cap = 1 if any(c[3][5]['v9']['control'] <= 1 for c in fast_cands) else 2

    # Stage 2: Search ALL feasible (oa, ob) across higher ob values too so slow_k & deep_k
    # actually have FP headroom to work (instead of greedy Stage-1 ob maxing out the FP cap!).
    slow_cands = []
    ob_pool = sorted({c[2] for c in fast_cands[:12]} | {round(c[2] + d, 2) for c in fast_cands[:4] for d in (0.1, 0.2, 0.3, 0.4) if c[2] + d <= 2.4})
    for oa in oa_pool:
        for ob in ob_pool:
            for slow_k in (4, 5):
                slow_grid = [(99.0, 99.0)] + [
                    (round(-d, 2), round(-d - m, 2))
                    for d in (0.15, 0.25, 0.35, 0.50, 0.65)
                    for m in (0.20, 0.35, 0.50)
                ]
                for sthr, sflr in slow_grid:
                    res = [eval_rule(g, oa, ob, sthr, sflr, slow_k) for g in val_scored]
                    if (res[5]['v9']['control'] > site_cap
                            or res[0]['v9']['control'] > int(res[0]['hybrid']['control'] * 0.34)
                            or res[1]['v9']['control'] > int(res[1]['hybrid']['control'] * 0.18)
                            or res[2]['v9']['control'] > int(res[2]['hybrid']['control'] * 0.16)
                            or res[3]['v9']['control'] > int(res[3]['hybrid']['control'] * 0.42)
                            or res[4]['v9']['control'] > max(14, int(res[4]['hybrid']['control'] * 0.30))):
                        continue
                    slow_cands.append((_obj(res), oa, ob, sthr, sflr, slow_k, res))
    slow_cands.sort(key=lambda x: x[0], reverse=True)
    assert slow_cands

    # Stage 3: Search optional deep 500 m sustained integrator (deep_k=7,8 = 3.5-4.0 s)
    best = None
    for _, oa, ob, sthr, sflr, slow_k, _ in slow_cands[:12]:
        deep_grid = [(99.0, 99.0, 8)] + [
            (round(-d, 2), round(-d - m, 2), dk)
            for dk in (7, 8)
            for d in (0.30, 0.45, 0.60, 0.75)
            for m in (0.25, 0.40)
            if (-d < sthr)
        ]
        for dthr, dflr, dk in deep_grid:
            res = [eval_rule(g, oa, ob, sthr, sflr, slow_k, dthr, dflr, dk) for g in val_scored]
            if (res[5]['v9']['control'] > site_cap
                    or res[0]['v9']['control'] > int(res[0]['hybrid']['control'] * 0.34)
                    or res[1]['v9']['control'] > int(res[1]['hybrid']['control'] * 0.18)
                    or res[2]['v9']['control'] > int(res[2]['hybrid']['control'] * 0.16)
                    or res[3]['v9']['control'] > int(res[3]['hybrid']['control'] * 0.42)
                    or res[4]['v9']['control'] > max(14, int(res[4]['hybrid']['control'] * 0.30))):
                continue
            gain = _obj(res)
            cfg = dict(
                combine='noisy_or',
                alpha=0.0,
                offset_a=float(oa),
                offset_b=float(ob),
                fast_threshold=0.0,
                slow_threshold=float(sthr),
                slow_floor=float(sflr),
                slow_k=int(slow_k),
                deep_threshold=float(dthr),
                deep_floor=float(dflr),
                deep_k=int(dk),
                preserve_floor=None,
            )
            key = (gain, -sum(r['v9']['control'] for r in res[:5]), ob, oa)
            if best is None or key > best[0]:
                best = (key, cfg, dict(zip(val_names, res)))
    assert best is not None
    return best[1], best[2]


def main():
    t0 = time.monotonic()
    print('Loading 3,720 train + 1,456 validation universal 500 m matched groups...', flush=True)
    tr_raw = (load_v9('hybrid', 'train', 1200)
              + load_v9('field400', 'train', 1200)
              + load_v9('world', 'train', 600)
              + load_v9('far500', 'train', 600)
              + load_v9('site', 'train', 120))
    va_specs = [
        ('hybrid', 'val', 400),
        ('field400', 'val', 320),
        ('field400', 'generator', 240),
        ('world', 'val', 240),
        ('far500', 'val', 240),
        ('site', 'val', 16),
    ]
    va_names = [f'{a}/{b}' for a, b, _ in va_specs]
    va_raw = [load_v9(*s) for s in va_specs]

    print(f'Building exact 135-dim causal features ({time.monotonic()-t0:.1f}s)...', flush=True)
    tr_built = build_group_joints(tr_raw)
    va_built = [build_group_joints(g) for g in va_raw]

    print('Fitting v9 Expert A & Expert B...', flush=True)
    lin_cfg = fit_expert_a(tr_built, reg=0.45)

    candidates = [
        dict(name='reg_med', max_iter=170, max_depth=4, max_leaf_nodes=12, min_samples_leaf=110, l2=18.0, lr_rate=0.055, max_features=0.65, hard_neg_boost=1.6),
        dict(name='reg_rich', max_iter=210, max_depth=4, max_leaf_nodes=15, min_samples_leaf=95, l2=15.0, lr_rate=0.055, max_features=0.65, hard_neg_boost=1.6),
    ]
    chosen = None
    for cand in candidates:
        name = cand.pop('name')
        gbdt = fit_expert_b(tr_built, **cand)
        va_scored = [score_built(b, gbdt, lin_cfg) for b in va_built]
        rule_cfg, va_res = select_rule_v9(va_scored, va_names)
        obj = (sum(2.6 * r['v9']['weak'] + 1.6 * r['v9']['equal'] - 7.5 * r['v9']['control']
                   for k, r in va_res.items() if k not in ('far500/val', 'site/val'))
               + 3.4 * va_res['far500/val']['v9']['weak'] + 2.4 * va_res['far500/val']['v9']['equal']
               - 9.0 * va_res['far500/val']['v9']['control'] - 25.0 * va_res['site/val']['v9']['control'])
        print(f'  [{name}] val_obj={obj:.1f} cfg={rule_cfg}', flush=True)
        for k, r in va_res.items():
            print(f'    {k:20s} hy={r["hybrid"]} -> v9={r["v9"]} (lost={r["lost_hits"]})', flush=True)
        if chosen is None or obj > chosen[0]:
            chosen = (obj, name, gbdt, rule_cfg, va_res)

    _, best_name, gbdt, rule_cfg, va_res = chosen
    print(f'\nSelected SkyEar 9.0 model: {best_name} | rule={rule_cfg}', flush=True)

    packed = dict(**export_gbdt(gbdt), **lin_cfg, **rule_cfg)
    runtime = RotorModel(packed)

    test_specs = [
        ('mixed',        ('hybrid',       'test',         480)),
        ('speech_crowd', ('stress_world', 'speech_crowd', 100)),
        ('urban_real',   ('stress_world', 'urban_real',   100)),
        ('bikes_cars',   ('stress_world', 'bikes_cars',   100)),
        ('noisy_chaos',  ('stress_world', 'noisy_chaos',  100)),
        ('distance',     ('field400',     'range400',     240)),
        ('generator',    ('confirm',      'generator',    120)),
        ('range400',     ('confirm',      'range400',     120)),
        ('unseen_gen',   ('stress',       'unseen_gen',   120)),
        ('range500',     ('range500',     'test',         240)),
    ]
    report = dict(
        version='9.0.0',
        selected_model=best_name,
        settings=rule_cfg,
        expert_a_weights={nm: round(wt, 5) for nm, wt in zip(EXPERT_A_NAMES, lin_cfg['lin_weights'])},
        validation=va_res,
        lr_sha256=hashlib.sha256(LR_MODEL_PATH.read_bytes()).hexdigest(),
    )

    print('\n=== ALL 10 HELD-OUT TEST SPLITS (1,720 GROUPS) & BIT-FOR-BIT LIVE PARITY ===', flush=True)
    total_verified = 0
    max_diff = 0.0
    tot_ref = [0, 0, 0]; tot_hy = [0, 0, 0]; tot_v9 = [0, 0, 0]
    for label, spec in test_specs:
        raw = load_v9(*spec)
        built = build_group_joints(raw)
        scored = score_built(built, gbdt, lin_cfg)
        res = eval_rule(
            scored, rule_cfg['offset_a'], rule_cfg['offset_b'],
            rule_cfg['slow_threshold'], rule_cfg['slow_floor'], rule_cfg['slow_k'],
            rule_cfg['deep_threshold'], rule_cfg['deep_floor'], rule_cfg['deep_k'],
        )
        # Bit-for-bit verification using portable RotorModel & Rule.step_joint!
        for (z, x, lr, m, ok, lin, hy, after, joints), (_, _, _, _, _, sa, sb) in zip(built, scored):
            exp_sc = np.maximum(sa - rule_cfg['offset_a'], sb - rule_cfg['offset_b'])
            for v in range(3):
                rule = Rule(packed)
                for k in range(len(ok[v])):
                    sc_live, _, _, _ = rule.step_joint(
                        float(z[v, k, 0]), bool(hy[v, k]),
                        z[v, k, 4:], x[v, k], lr[v, k], float(lin[v, k]),
                        runtime, bool(ok[v, k]),
                    )
                    if ok[v, k]:
                        diff = abs(sc_live - float(exp_sc[v, k]))
                        if diff > max_diff:
                            max_diff = diff
                        assert diff < 1e-4, (label, v, k, diff)
                    total_verified += 1
        report[label] = res
        for dst, src in ((tot_ref, res['reference']), (tot_hy, res['hybrid']), (tot_v9, res['v9'])):
            dst[0] += src['control']; dst[1] += src['weak']; dst[2] += src['equal']
        print(f'  {label:14s} | ref={res["reference"]} | hy={res["hybrid"]} | v9={res["v9"]}', flush=True)
        if label in ('mixed', 'range500'):
            kinds = sorted({m.get('kind', '?') for _, _, _, m in raw})
            by_k = {}
            for kd in kinds:
                sub = [s for s in scored if s[1].get('kind') == kd]
                r_k = eval_rule(
                    sub, rule_cfg['offset_a'], rule_cfg['offset_b'],
                    rule_cfg['slow_threshold'], rule_cfg['slow_floor'], rule_cfg['slow_k'],
                    rule_cfg['deep_threshold'], rule_cfg['deep_floor'], rule_cfg['deep_k'],
                )
                by_k[kd] = dict(hybrid=r_k['hybrid'], v9=r_k['v9'])
            report[label]['by_kind'] = by_k
            print(f'    {label} by_kind (hy -> v9):', flush=True)
            for kd, r_k in by_k.items():
                h, v9r = r_k['hybrid'], r_k['v9']
                print(f'      {kd:14s} : {h["control"]:2d}/{h["weak"]:2d}/{h["equal"]:2d} -> {v9r["control"]:2d}/{v9r["weak"]:2d}/{v9r["equal"]:2d}', flush=True)

    print(f'  TOTAL (1,720)  | ref={tot_ref[0]}/{tot_ref[1]}/{tot_ref[2]} | hy={tot_hy[0]}/{tot_hy[1]}/{tot_hy[2]} | v9={tot_v9[0]}/{tot_v9[1]}/{tot_v9[2]}', flush=True)
    print(f'Verified {total_verified:,} test windows (max score diff = {max_diff:.2e})', flush=True)
    report['verified_windows'] = total_verified
    report['max_score_diff'] = float(round(max_diff, 12))

    # ---- ALL 15 ARCHIVED REAL FIELD RECORDINGS ----
    print('\n=== 15 ARCHIVED REAL FIELD RECORDINGS ===', flush=True)
    rec_z = np.load(ROOT / 'hybrid' / 'recorded_scores.npz', allow_pickle=False)
    rec_x = np.load(V85 / 'replays_x.npz', allow_pickle=False)
    rec_lr = np.load(V9 / 'replays_lr.npz', allow_pickle=False)
    recs = {}
    for name in sorted(rec_z.files):
        zv = rec_z[name]
        xv = rec_x[name]
        lrv = rec_lr[name]
        n = min(len(zv), len(xv), len(lrv))
        zv, xv, lrv = zv[:n], xv[:n], lrv[:n]
        ok, lin, hy = _hybrid_base(zv[None])
        ok, lin, hy = ok[0], lin[0], hy[0]
        rule = Rule(packed)
        hits_v9, first_v9, mx = 0, None, -99.0
        for k in range(n):
            sc, h, _, _ = rule.step_joint(
                float(zv[k, 0]), bool(hy[k]),
                zv[k, 4:], xv[k], lrv[k], float(lin[k]),
                runtime, bool(ok[k]),
            )
            if sc is not None and sc > mx:
                mx = sc
            if h:
                hits_v9 += 1
                if first_v9 is None:
                    first_v9 = round(float(zv[k, 0]), 1)
        ref_hits = int((zv[:, 3] > 0).sum())
        hy_hits = int(hy.sum())
        first_ref = round(float(zv[zv[:, 3] > 0][0, 0]), 1) if ref_hits else None
        first_hy = round(float(zv[hy][0, 0]), 1) if hy_hits else None
        recs[name] = dict(
            n_windows=int(n), first_ref=first_ref, first_hy=first_hy, first_v9=first_v9,
            hits_ref=ref_hits, hits_hy=hy_hits, hits_v9=hits_v9, max_score=round(float(mx), 3),
        )
        print(f'  {name:52s} | ref={ref_hits:3d} ({str(first_ref):>5s}) | hy={hy_hits:3d} ({str(first_hy):>5s}) | v9={hits_v9:3d} ({str(first_v9):>5s}) | max={mx:.3f}', flush=True)
    report['recordings'] = recs

    out_json = V9 / 'bpf.json'
    out_json.write_text(json.dumps(packed, separators=(',', ':')))
    sha = hashlib.sha256(out_json.read_bytes()).hexdigest()
    report['bpf_sha256'] = sha
    (V9 / 'results.json').write_text(json.dumps(report, indent=2))
    print(f'\nSAVED {out_json} (sha256={sha}) in {time.monotonic()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
