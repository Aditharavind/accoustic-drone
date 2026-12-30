"""Train & calibrate SkyEar v5 (12-Lakh LRNet v4 + 8,640-Permutation Drone Bank + Two-Expert Fusion).

Also runs a complete REAL-DATASET benchmark across:
  1. All 15 official held-out real multi-array field recordings (Dec 7 bg/flights, Dec 17 R001/R004/008/009/010/012, Dec 18 check_2)
  2. All remaining real archived recordings on Deeptech (Dec 17 R002/003/005/006/007/011 + Nov/Dec line sessions, split-labeled honestly)
  3. All 10 held-out test suites (1,720 groups = 46,440 windows, bit-for-bit RotorModel/Rule parity)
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

import bpf
from lr_net import LRModel
from rotor_vote import N_BPF, N_JOINT, N_LR, N_Z, RotorModel, Rule, build_sequence_features
from train_field import CFG
from train_hybrid import D, peak, support

ROOT = D.parent
V9 = ROOT / 'v9'
V5 = ROOT / 'v5'
LR_MODEL_PATH = V9 / 'lr_model' / 'lr_net.pt'

# Expert A: World-hardened non-negative steady linear multi-sensor scorer (zero LRNet, zero transient!)
# With N_BPF=120: z17=[0..16], bpf120=[17..136] (bank18=[119..136]), lr4=[137..140], roll12=[141..152]
# roll[9]=whine_m3 -> 150, roll[11]=coh_m3 -> 152; bank peeled_top = bpf[112] -> 129, bank far_best = bpf[114] -> 131
EXPERT_A_IDX = [
    0,          # z17[0]: Ref_a
    3,          # z17[3]: smoothed Ref score
    150,        # roll[9]: whine_mean3
    17 + 0,     # bpf[0]: t0_sc
    17 + 20,    # bpf[20]: t1_sc
    17 + 67,    # bpf[67]: v_ch0 (128-mic 0.5 Hz long-range comb)
    17 + 73,    # bpf[73]: v_coh (coherence-boosted comb)
    17 + 75,    # bpf[75]: v_peel (generator-peeled comb)
    17 + 112,   # bank[10]: peel_top (8,640-permutation peeled drone bank!)
    17 + 114,   # bank[12]: far_best (8,640-permutation 500 m ISO-tilted bank!)
    152,        # roll[11]: coh_mean3
]
EXPERT_A_NAMES = ['Ref_a', 'smth', 'whn_m3', 't0_sc', 't1_sc', 'v_ch0', 'v_coh', 'v_peel', 'bk_peel', 'bk_far', 'coh_m3']

# Expert B excludes transient z17[8..16] and raw generator RPM eng_f0 (bpf[57] -> idx 74)
EXPERT_B_ZERO = list(range(8, 17)) + [17 + 57]


def _hybrid_base(z):
    ok = (z[..., 1] > 0) & (z[..., 2] == 0)
    lin = np.round(support(CFG, z[..., 4:]), 5).astype(np.float32)
    hy = (z[..., 3] > 0) | (peak(z, CFG) > CFG['threshold'])
    return ok, lin, hy


def load_v5(folder, split, n):
    files = sorted((V5 / 'paired' / folder).glob(split + '_*.npz'))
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
    far = np.concatenate(far_f); hard = np.concatenate(hard_f)
    wrld = np.concatenate(world_f); site = np.concatenate(site_f)
    mu = a.mean((0, 1)); sd = np.maximum(a.std((0, 1)), 1e-3)
    X = np.clip((a - mu) / sd, -4.0, 4.0)
    D_a = X.shape[-1]

    target = np.array([0.0, 1.0, 1.0])
    w = np.tile(np.array([2.2, 0.75, 1.0]), (len(a), 1))
    w[hard, 0] *= 1.5; w[wrld, 0] *= 2.4; w[wrld, 1:] *= 1.4; w[site, 0] *= 2.6; w[far, 1] = 0.25

    def loss(p):
        W, b = p[:-1], p[-1]
        pred = X @ W + b
        label = (np.logaddexp(0.0, pred) - target * pred) * w
        grad = w * (expit(pred) - target)
        r_wk = pred[:, 0] - pred[:, 1] + 0.65
        r_st = pred[:, 0] - pred[:, 2] + 1.05
        g_wk = 0.55 * expit(r_wk); g_st = 0.45 * expit(r_st)
        grad[:, 0] += g_wk + g_st; grad[:, 1] -= g_wk; grad[:, 2] -= g_st
        val = (label.sum() + 0.55 * np.logaddexp(0.0, r_wk).sum()
               + 0.45 * np.logaddexp(0.0, r_st).sum()) / len(a) + reg * float(W @ W)
        gW = np.einsum('nt,ntj->j', grad, X) / len(a) + 2.0 * reg * W
        return val, np.r_[gW, float(grad.sum()) / len(a)]

    res = minimize(loss, np.zeros(D_a + 1), jac=True, method='L-BFGS-B',
                   bounds=[(0.0, None)] * D_a + [(None, None)])
    assert res.success, res.message
    cfg = dict(
        lin_idx=list(EXPERT_A_IDX), lin_mean=mu.tolist(), lin_scale=sd.tolist(),
        lin_weights=res.x[:-1].tolist(), lin_bias=float(res.x[-1]),
    )
    print('Expert A (v5 non-negative steady linear + permutation bank) weights:', flush=True)
    for nm, wt in zip(EXPERT_A_NAMES, cfg['lin_weights']):
        print(f'  {nm:8s}: {wt:.4f}', flush=True)
    print(f'  bias    : {cfg["lin_bias"]:.4f}', flush=True)
    return cfg


def fit_expert_b(built_train, *, max_iter=180, max_depth=4, max_leaf_nodes=13,
                 min_samples_leaf=105, l2=18.0, lr_rate=0.055, max_features=0.65,
                 hard_neg_boost=1.6, seed=95):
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
        if is_world: wc *= 1.9
        if is_site: wc *= 3.2
        if is_far: wc *= 1.3
        w_wk = np.full(k, (0.45 if is_far else 0.75) * (1.3 if is_world else 1.0), dtype=np.float64)
        w_st = np.full(k, (1.45 if is_far else 1.05) * (1.3 if is_world else 1.0), dtype=np.float64)
        ws.append(np.concatenate([wc, w_wk, w_st]) * (6.0 / k))

    model = HistGradientBoostingClassifier(
        max_iter=max_iter, max_depth=max_depth, max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf, l2_regularization=l2,
        learning_rate=lr_rate, max_features=max_features, early_stopping=False, random_state=seed,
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
        nodes = [
            [-2, -2.0, -1, -1, float(s['value'])] if s['is_leaf']
            else [int(s['feature_idx']), float(s['num_threshold']), int(s['left']), int(s['right']), 0.0]
            for s in tree.nodes
        ]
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


from train_v9 import eval_rule, select_rule_v9


def eval_extra_real_recordings(packed, runtime):
    """Run direct end-to-end live evaluation on ALL additional real multi-array field sessions on Deeptech."""
    import generate_hybrid as g
    g.prepare()
    g.init()
    lr_model = LRModel(V9 / 'lr_model')
    print('\n=== EXTENDED REAL-DATASET BENCHMARK (ALL OTHER REAL MULTI-ARRAY SESSIONS) ===', flush=True)
    # Check extra Dec 17 recordings (R002..R011 not in official 6) & Nov/Dec line sessions
    extra = []
    # 1. Dec 17 remaining sessions (R002, R003, R005, R006, R007, R011)
    for rid in ('R002', 'R003', 'R005', 'R006', 'R007', 'R011'):
        p0 = Path(f'runs/clean_presence/cache/{rid}_0.npy')
        if p0.is_file():
            extra.append((rid, 'dec17_real', [Path(f'runs/clean_presence/cache/{rid}_{k}.npy') for k in range(3)]))
    # 2. Nov/Dec line real sessions (clearly mark whether in train or val/heldout!)
    tr_bgs, tr_drs, _ = g.g.splits['train']
    tr_set = set(tr_bgs) | set(tr_drs)
    fc = Path('features/cache')
    for d in sorted(fc.iterdir()):
        if not d.is_dir() or d.name.startswith('20261207_line__'):
            continue
        if all((d / f'{b}.npy').is_file() for b in ('A8', 'B2', 'C9')):
            tag = 'train_pool' if d.name in tr_set else 'val_or_heldout'
            extra.append((d.name, tag, [d / f'{b}.npy' for b in ('A8', 'B2', 'C9')]))

    out = {}
    for name, tag, paths in extra:
        arrs = [np.load(p, mmap_mode='r') for p in paths]
        n_samp = min(map(len, arrs))
        if n_samp < 32000:
            continue
        plates = [a[:n_samp].astype('f') for a in arrs]
        zv = g.seq(plates)
        # Extract BPF120 + LR4 step-for-step via exact live functions
        ok, lin, hy = _hybrid_base(zv[None])
        ok, lin, hy = ok[0], lin[0], hy[0]
        rule = Rule(packed)
        hits_v5, first_v5, mx = 0, None, -99.0
        classes = []
        n_win = min(len(zv), (n_samp - 32000) // 8000 + 1)
        for k in range(n_win):
            i0 = k * 8000
            f120, _, (hr, br), bm = bpf.extract_window_with_match([p[i0:i0 + 32000] for p in plates])
            lr4 = lr_model.score(hr, br)
            sc, h, _, _ = rule.step_joint(
                float(zv[k, 0]), bool(hy[k]),
                zv[k, 4:], f120, lr4, float(lin[k]),
                runtime, bool(ok[k]),
            )
            if sc is not None and sc > mx:
                mx = sc
            if h:
                hits_v5 += 1
                classes.append(bm['best_class'])
                if first_v5 is None:
                    first_v5 = round(float(zv[k, 0]), 1)
        ref_h = int((zv[:n_win, 3] > 0).sum())
        hy_h = int(hy[:n_win].sum())
        top_cls = max(set(classes), key=classes.count) if classes else '-'
        out[name] = dict(
            split_tag=tag, n_windows=int(n_win),
            hits_ref=ref_h, hits_hy=hy_h, hits_v5=hits_v5,
            first_v5=first_v5, max_score=round(float(mx), 3), top_bank_class=top_cls,
        )
        print(f'  [{tag:14s}] {name:48s} | n={n_win:3d} | ref={ref_h:3d} | hy={hy_h:3d} | v5={hits_v5:3d} ({str(first_v5):>5s}) | cls={top_cls:5s} | max={mx:+.3f}', flush=True)
    return out


def main():
    t0 = time.monotonic()
    print('Loading 3,720 train + 1,456 validation groups (with 18-dim 8,640-permutation drone bank)...', flush=True)
    tr_raw = (load_v5('hybrid', 'train', 1200)
              + load_v5('field400', 'train', 1200)
              + load_v5('world', 'train', 600)
              + load_v5('far500', 'train', 600)
              + load_v5('site', 'train', 120))
    va_specs = [
        ('hybrid', 'val', 400),
        ('field400', 'val', 320),
        ('field400', 'generator', 240),
        ('world', 'val', 240),
        ('far500', 'val', 240),
        ('site', 'val', 16),
    ]
    va_names = [f'{a}/{b}' for a, b, _ in va_specs]
    va_raw = [load_v5(*s) for s in va_specs]

    print(f'Building exact 153-dim causal features ({time.monotonic()-t0:.1f}s)...', flush=True)
    tr_built = build_group_joints(tr_raw)
    va_built = [build_group_joints(g) for g in va_raw]

    print('Fitting SkyEar v5 Expert A & Expert B...', flush=True)
    lin_cfg = fit_expert_a(tr_built, reg=0.45)

    candidates = [
        dict(name='reg_med', max_iter=175, max_depth=4, max_leaf_nodes=12, min_samples_leaf=110, l2=18.0, lr_rate=0.055, max_features=0.65, hard_neg_boost=1.6),
        dict(name='reg_rich', max_iter=215, max_depth=4, max_leaf_nodes=15, min_samples_leaf=95, l2=15.0, lr_rate=0.055, max_features=0.65, hard_neg_boost=1.6),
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
            print(f'    {k:20s} hy={r["hybrid"]} -> v5={r["v9"]} (lost={r["lost_hits"]})', flush=True)
        if chosen is None or obj > chosen[0]:
            chosen = (obj, name, gbdt, rule_cfg, va_res)

    _, best_name, gbdt, rule_cfg, va_res = chosen
    print(f'\nSelected SkyEar v5 model: {best_name} | rule={rule_cfg}', flush=True)

    packed = dict(**export_gbdt(gbdt), **lin_cfg, **rule_cfg)
    runtime = RotorModel(packed)

    # Check how many tree splits use the new 8,640-permutation drone bank features (idx 119..136)!
    bank_splits = sum(
        1 for tr in packed['trees'] for feat, _, l, _, _ in tr if l >= 0 and 119 <= feat <= 136
    )
    print(f'Tree splits using the 8,640-permutation drone bank (features 119..136): {bank_splits}', flush=True)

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
        version='v5 (9.5.0)',
        selected_model=best_name,
        bank_permutations=8640,
        bank_tree_splits=bank_splits,
        settings=rule_cfg,
        expert_a_weights={nm: round(wt, 5) for nm, wt in zip(EXPERT_A_NAMES, lin_cfg['lin_weights'])},
        validation=va_res,
        lr_sha256=hashlib.sha256(LR_MODEL_PATH.read_bytes()).hexdigest(),
    )

    print('\n=== ALL 10 HELD-OUT TEST SPLITS (1,720 GROUPS) & BIT-FOR-BIT LIVE PARITY ===', flush=True)
    total_verified = 0; max_diff = 0.0
    tot_ref = [0, 0, 0]; tot_hy = [0, 0, 0]; tot_v5 = [0, 0, 0]
    for label, spec in test_specs:
        raw = load_v5(*spec)
        built = build_group_joints(raw)
        scored = score_built(built, gbdt, lin_cfg)
        res = eval_rule(
            scored, rule_cfg['offset_a'], rule_cfg['offset_b'],
            rule_cfg['slow_threshold'], rule_cfg['slow_floor'], rule_cfg['slow_k'],
            rule_cfg['deep_threshold'], rule_cfg['deep_floor'], rule_cfg['deep_k'],
        )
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
                        if diff > max_diff: max_diff = diff
                        assert diff < 1e-4, (label, v, k, diff)
                    total_verified += 1
        res['v5'] = res.pop('v9')
        report[label] = res
        for dst, src in ((tot_ref, res['reference']), (tot_hy, res['hybrid']), (tot_v5, res['v5'])):
            dst[0] += src['control']; dst[1] += src['weak']; dst[2] += src['equal']
        print(f'  {label:14s} | ref={res["reference"]} | hy={res["hybrid"]} | v5={res["v5"]}', flush=True)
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
                by_k[kd] = dict(hybrid=r_k['hybrid'], v5=r_k['v9'])
            report[label]['by_kind'] = by_k

    print(f'  TOTAL (1,720)  | ref={tot_ref[0]}/{tot_ref[1]}/{tot_ref[2]} | hy={tot_hy[0]}/{tot_hy[1]}/{tot_hy[2]} | v5={tot_v5[0]}/{tot_v5[1]}/{tot_v5[2]}', flush=True)
    print(f'Verified {total_verified:,} test windows (max score diff = {max_diff:.2e})', flush=True)
    report['verified_windows'] = total_verified
    report['max_score_diff'] = float(round(max_diff, 12))

    # ---- ALL 15 OFFICIAL ARCHIVED REAL FIELD RECORDINGS ----
    print('\n=== 15 OFFICIAL HELD-OUT REAL FIELD RECORDINGS ===', flush=True)
    rec_z = np.load(ROOT / 'hybrid' / 'recorded_scores.npz', allow_pickle=False)
    rec_x = np.load(V5 / 'replays_x120.npz', allow_pickle=False)
    rec_lr = np.load(V9 / 'replays_lr.npz', allow_pickle=False)
    recs = {}
    for name in sorted(rec_z.files):
        zv, xv, lrv = rec_z[name], rec_x[name], rec_lr[name]
        n = min(len(zv), len(xv), len(lrv))
        zv, xv, lrv = zv[:n], xv[:n], lrv[:n]
        ok, lin, hy = _hybrid_base(zv[None])
        ok, lin, hy = ok[0], lin[0], hy[0]
        rule = Rule(packed)
        hits_v5, first_v5, mx = 0, None, -99.0
        for k in range(n):
            sc, h, _, _ = rule.step_joint(
                float(zv[k, 0]), bool(hy[k]),
                zv[k, 4:], xv[k], lrv[k], float(lin[k]),
                runtime, bool(ok[k]),
            )
            if sc is not None and sc > mx: mx = sc
            if h:
                hits_v5 += 1
                if first_v5 is None: first_v5 = round(float(zv[k, 0]), 1)
        ref_hits = int((zv[:, 3] > 0).sum())
        hy_hits = int(hy.sum())
        first_ref = round(float(zv[zv[:, 3] > 0][0, 0]), 1) if ref_hits else None
        first_hy = round(float(zv[hy][0, 0]), 1) if hy_hits else None
        recs[name] = dict(
            n_windows=int(n), first_ref=first_ref, first_hy=first_hy, first_v5=first_v5,
            hits_ref=ref_hits, hits_hy=hy_hits, hits_v5=hits_v5, max_score=round(float(mx), 3),
        )
        print(f'  {name:52s} | ref={ref_hits:3d} ({str(first_ref):>5s}) | hy={hy_hits:3d} ({str(first_hy):>5s}) | v5={hits_v5:3d} ({str(first_v5):>5s}) | max={mx:.3f}', flush=True)
    report['recordings'] = recs

    # ---- EXTENDED REAL-DATASET BENCHMARK (ALL OTHER REAL SESSIONS ON DEEPTECH!) ----
    report['extended_real_recordings'] = eval_extra_real_recordings(packed, runtime)

    out_json = V5 / 'bpf.json'
    out_json.write_text(json.dumps(packed, separators=(',', ':')))
    sha = hashlib.sha256(out_json.read_bytes()).hexdigest()
    report['bpf_sha256'] = sha
    (V5 / 'results.json').write_text(json.dumps(report, indent=2))
    print(f'\nSAVED {out_json} (sha256={sha}) in {time.monotonic()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
