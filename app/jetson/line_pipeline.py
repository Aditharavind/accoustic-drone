"""
Detection pipeline for the flexible layout (2 or more arrays, all facing forward).

Per array (every update, all active arrays in parallel threads):
  raw 128 ch -> beam power on a forward grid (bearing -70..70, elevation el_min..el_max) -> time averaging
  -> harmonic-comb strength G(f0) -> z(f0) against the learned BACKGROUND of that array -> candidates
  (distinct pitches) -> direction from the harmonic bins (coarse grid, 2 deg refine) -> elevation gate.
All arrays: same pitch + rays that cross -> triangulated X, Y, Z (line_core.associate) -> 3D tracker (in app).
"""
import os, math, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import drone_core as dc
from pipeline import DetectorPipeline, harm_bins, explained, range_from_level
from fast_pipeline import PROFILES, harmonic_profile, profile_match, SNAP_HOP
import line_core as lc

import sys
HERE = (os.path.dirname(sys.executable) if getattr(sys, 'frozen', False)      # exe: files next to the exe
        else os.path.dirname(os.path.abspath(__file__)))
BG_DIR = os.path.join(HERE, 'bg_models')
CLF_PATH = os.path.join(HERE, 'drone_classifier.npz')


def det_features(d):
    """Features of one detection: harmonic fingerprint (24 multiples of f0/2, normalised), pitch, strength,
    elevation, beam level. Used by the drone / other-sound classifier trained on YOUR recordings."""
    pr = np.asarray(d['profile'], float)
    prn = pr / (np.linalg.norm(pr) + 1e-6)
    return np.concatenate([prn, [d['f0'] / 300.0, min(d['score'], 60) / 20.0, d['elev'] / 30.0,
                                 (pr > 3).mean(), pr[1::2].mean() / (pr[0::2].mean() + 1e-3)]])


class DroneClassifier:
    def __init__(self, path=CLF_PATH):
        self.ok = False
        if os.path.exists(path):
            m = np.load(path)
            self.mean, self.scale, self.coef, self.b = m['mean'], m['scale'], m['coef'], float(m['intercept'])
            self.info = str(m['info']) if 'info' in m.files else ''
            self.ok = True

    def p(self, d):
        if not self.ok:
            return None
        z = (det_features(d) - self.mean) / self.scale
        return float(1 / (1 + np.exp(-(z @ self.coef + self.b))))


def load_mic_layout():
    import json
    with open(os.path.join(HERE, 'calibration.json'), encoding='utf-8') as source:
        c = json.load(source)
    return dc.local_layout(c['geometry_scale'], c.get('rot90', 0), c.get('mirror', False)), c


class LinePipeline:
    def __init__(self, layout, profile='fast', az_half=70.0, az_step=5.0, el_min=-12.0, el_max=60.0, el_step=6.0,
                 fmin=300.0, fmax=3200.0):
        p = PROFILES[profile]
        layout = lc.normalize(layout)
        self.profile, self.layout = profile, layout
        self.win, self.hop, self.confirm, self.tau = p['win'], p['hop'], p['confirm'], p['tau']
        self.hop_s = self.hop / dc.FS
        self.c_sound = lc.speed_of_sound(layout.get('temp_c', 25.0))
        local, cal = load_mic_layout()
        sig = cal.get('signature') or {}
        self.template = np.array(sig['profile'], np.float32) if sig.get('profile') else None
        self.sig = sig
        b = np.arange(-az_half, az_half + 1e-6, az_step)
        e = np.arange(el_min, el_max + 1e-6, el_step)
        B, E = np.meshgrid(b, e)
        b_rel, self.e, self.shape = B.ravel(), E.ravel(), (len(e), len(b))
        self.el_lim = (el_min - 6, 85.0)
        self.names = lc.active_names(layout)
        if not self.names:
            raise ValueError('no array switched on in the layout')
        self.node = lc.is_node(layout)          # 360-degree node: plates face outward, direction-only targets
        # look directions of every plate: +-az_half around the way the plate faces (line mode: all face front)
        self.grid = {}
        for n in self.names:
            yaw = lc.facing_of(layout, n)
            bw = np.asarray(dc.wrap180(b_rel + yaw), float)
            self.grid[n] = dict(b=bw, uv=lc.rel_vec(bw, self.e), yaw=yaw)
        self.b, self.uv = self.grid[self.names[0]]['b'], self.grid[self.names[0]]['uv']
        self.centers = {n: lc.center(layout, n) for n in self.names}
        self.normals = {n: lc.plate_axes(layout, n)[0] for n in self.names}
        self.bf = {}
        for n in self.names:
            bf = dc.Beamformer(lc.mic_positions(layout, n, local), self.grid[n]['uv'], self.c_sound, p['nfft'],
                               fmin, fmax)
            DetectorPipeline.steering(bf)
            self.bf[n] = bf
        self.fb = self.bf[self.names[0]].fb
        self.hd = dc.HarmonicDetector(self.fb)
        self.hd.fast_floor = True
        self.nf0 = len(self.hd.f0)
        self.snap_hop = max(SNAP_HOP, p['nfft'] // 2)
        self.threshold = 8.0
        self.el_gate = 0.0                    # ignore detections below this elevation (road traffic)
        self.require_two = True
        self.force_all = False
        self.state = {}
        self.bg = {n: [np.zeros(self.nf0, np.float32), np.ones(self.nf0, np.float32)] for n in self.names}
        self.bg_loaded, self.bg_path, self.bg_meta = False, None, {}
        self.pool = ThreadPoolExecutor(max(1, len(self.names)))
        self.clf = DroneClassifier()
        self.collect_all = False             # training: keep every candidate (no elevation gate)
        self.focus_threshold = 4.5           # lower threshold inside the window of a LOCKED target
        self.echo_suppress = True            # one pitch = one drone (wall / ground echoes removed)

    # ---------------------------------------------------------- background
    def load_bg(self, path):
        self.bg = {n: [np.zeros(self.nf0, np.float32), np.ones(self.nf0, np.float32)] for n in self.names}
        self.bg_loaded, self.bg_path, self.bg_meta = False, path, {}
        if path and os.path.exists(path):
            m = np.load(path)
            ok = 0
            for n in self.names:
                if n + '_mu' in m.files and m[n + '_mu'].shape == (self.nf0,):
                    self.bg[n] = [m[n + '_mu'].astype(np.float32), np.maximum(m[n + '_sd'], 0.05).astype(np.float32)]
                    ok += 1
            self.bg_loaded = ok > 0
            for k in ('threshold', 'created', 'seconds', 'profile', 'name', 'layout_key'):
                if k in m.files:
                    v = m[k]
                    self.bg_meta[k] = v.item() if v.shape == () else v
        return self.bg_loaded

    def layout_key(self):
        L = self.layout
        return '|'.join('%s:%.2f:%.1f' % (n, L['arrays'][n]['height_m'], L['arrays'][n].get('tilt_deg', 0))
                        for n in self.names)

    @staticmethod
    def model_from_G(G):
        out = {}
        for n, g in G.items():
            g = np.array([x for x in g if x is not None])
            if not len(g):
                continue
            sd = g.std(0)
            out[n + '_mu'] = g.mean(0).astype(np.float32)
            out[n + '_sd'] = np.maximum(sd, np.percentile(sd, 25)).astype(np.float32)
        return out

    def reset(self):
        self.state = {}

    # ---------------------------------------------------------- per array
    def comb_matrix(self, P):
        E = self.hd.tonal_excess(P)
        Em = np.maximum(np.maximum(E, np.roll(E, 1, 0)), np.roll(E, -1, 0))
        Ec = np.clip(Em, 0, 15)
        return (Ec[self.hd.idx] * self.hd.msk[:, :, None]).sum(1) / self.hd.nh[:, None], E

    def array_stage(self, n, x):
        bf = self.bf[n]
        X = bf.snapshots(x, self.snap_hop)
        P = DetectorPipeline.beam_power(bf, X)
        a = math.exp(-self.hop_s / self.tau) if self.tau > 0 else 0.0
        Pa = self.state.get(n)
        P = P if Pa is None else a * Pa + (1 - a) * P
        self.state[n] = P
        S, E = self.comb_matrix(P)
        G = S.max(1)
        mu, sd = self.bg[n]
        lvl = float(20 * np.log10(np.sqrt(np.mean((x[-self.hop:] - x[-self.hop:].mean(0)) ** 2)) / 32768 + 1e-9))
        return dict(n=n, X=X, P=P, S=S, E=E, G=G, z=(G - mu) / sd, level=lvl)

    def candidates(self, st, max_c=3):
        z, f0 = st['z'], self.hd.f0
        out = []
        for i in np.argsort(-z):
            if z[i] < self.threshold or len(out) >= max_c:
                break
            if all(explained(f0[i], f0[j]) < 0.5 and explained(f0[j], f0[i]) < 0.5 and abs(f0[i] / f0[j] - 1) > 0.07
                   for j in out):
                out.append(i)
        return out

    def localise(self, st, fi, mask=None):
        n, bf = st['n'], self.bf[st['n']]
        f0 = self.hd.f0[fi]
        hk = harm_bins(f0, self.fb, self.hd.df, 450.0)
        if len(hk) < 2:
            hk = harm_bins(f0, self.fb, self.hd.df, self.fb[0])
        P = st['P']
        nb = len(P)
        Ph = np.maximum(np.maximum(P[hk], P[np.clip(hk + 1, 0, nb - 1)]), P[np.clip(hk - 1, 0, nb - 1)])
        Lc = (Ph / Ph.max(1, keepdims=True)).mean(0)
        if mask is not None:                       # focused search: only inside the lock window
            Lc = np.where(mask, Lc, -1.0)
        k = int(np.argmax(Lc))
        A, Eg = np.meshgrid(np.arange(-8, 8.1, 2), np.arange(-8, 8.1, 2))
        g = self.grid[n]
        rel = float(dc.wrap180(g['b'][k] - g['yaw']))
        bb = np.asarray(dc.wrap180(np.clip(rel + A.ravel(), -85, 85) + g['yaw']), float)
        ee = np.clip(self.e[k] + Eg.ravel(), self.el_lim[0], self.el_lim[1])
        u = lc.rel_vec(bb, ee)
        X = st['X']
        kk = np.unique(np.concatenate([hk - 1, hk, hk + 1]))
        kk = kk[(kk >= 0) & (kk < X.shape[1])]
        tau = u @ (bf.pos - bf.pos.mean(0)).T / bf.c
        ph = np.exp(-2j * np.pi * bf.fb[kk][:, None, None] * tau[None]).astype(np.complex64)
        Bm = np.einsum('kdm,tkm->kdt', ph, X[:, kk])
        Pf = (np.abs(Bm) ** 2).mean(2) / (bf.pos.shape[0] ** 2)
        Lf = (Pf / Pf.max(1, keepdims=True)).mean(0)
        jf = int(np.argmax(Lf))
        lvl = 10 * np.log10(Pf[np.isin(kk, hk), jf].sum() + 1e-12)
        prof = harmonic_profile(st['E'][:, k], self.fb, f0)
        return dict(bearing=float(bb[jf]), elev=float(ee[jf]), u=u[jf], coarse_k=k, level_db=float(lvl),
                    profile=prof, match=profile_match(prof, self.template) if self.template is not None else None)

    # ---------------------------------------------------------- target lock (focus)
    def focus_dets(self, st, focus, have):
        """For every LOCKED target: look only in the area where it is expected (predicted position, window grows
        while it is missing) with a LOWER threshold. A drone that is already known is kept even when its sound
        drops for a moment (gust, rotor orientation, throttle change)."""
        out = []
        n = st['n']
        c = self.centers[n]
        S, f0s = st['S'], self.hd.f0
        mu, sd = self.bg[n]
        for fc in focus:
            if fc.get('p') is not None:
                u = np.asarray(fc['p'], float) - c
            else:
                u = np.asarray(fc['u'], float)
            u = u / (np.linalg.norm(u) + 1e-9)
            if any(lc.ang(d['u'], u) < 12 for d in have + out):
                continue                            # normal detection already covers this target
            rad = min(25.0, 9.0 + 3.0 * fc.get('miss', 0))
            mask = np.degrees(np.arccos(np.clip(self.grid[n]['uv'] @ u, -1, 1))) < rad
            if not mask.any():
                continue
            zf = (S[:, mask].max(1) - mu) / sd
            if fc.get('f0'):
                r = f0s / fc['f0']
                ok = np.zeros(len(f0s), bool)
                for q in (0.5, 1.0, 2.0):
                    ok |= np.abs(r / q - 1) < 0.12      # same drone: same pitch (or octave), throttle drift allowed
                zf = np.where(ok, zf, -1e9)
            fi = int(np.argmax(zf))
            if zf[fi] < self.focus_threshold:
                continue
            d = self.localise(st, fi, mask)
            if lc.ang(d['u'], u) > rad + 2:
                continue
            d.update(array=n, f0=float(f0s[fi]), score=float(zf[fi]), focused=True, track_id=fc.get('id'))
            d['p_drone'] = self.clf.p(d)
            out.append(d)
        return out

    def lock_fix(self, dets, focus, targets):
        """A LOCKED target that normal matching missed (e.g. the arrays report different harmonics of the same
        drone): if every array hears something inside the lock window, the position comes from those
        directions - the LOCATION agrees, so the pitch does not have to."""
        out = []
        if self.node:                   # one mast: no triangulation (focus_dets already keeps locked targets)
            return out
        o = np.mean([self.centers[n] for n in self.names], 0)
        for fc in focus:
            pe = fc.get('p')
            ue = np.asarray(fc['u'], float) if pe is None else None
            if pe is not None:
                if any(t['p'] is not None and np.linalg.norm(t['p'] - pe) < max(3.0, 0.3 * np.linalg.norm(pe - o))
                       for t in targets):
                    continue
            elif any(lc.ang(t['u'], ue) < 10 for t in targets):
                continue
            rad = min(25.0, 9.0 + 3.0 * fc.get('miss', 0))
            pick = {}
            for n, ds in dets.items():
                c = self.centers[n]
                ref = (np.asarray(pe) - c) if pe is not None else ue
                best = [d for d in ds if lc.ang(d['u'], ref) < rad]
                if best:
                    pick[n] = max(best, key=lambda d: d['score'])
            if len(pick) < 2:
                continue
            cs = [self.centers[n] for n in pick]
            us = [pick[n]['u'] for n in pick]
            p = lc.ls_point(cs, us)
            res = max(lc.ang(u, p - c) for u, c in zip(us, cs))
            if p[1] < 0.3 or res > 8.0:
                continue
            R, sr, q = lc.fix_quality(p, cs)
            ds = list(pick.values())
            out.append(dict(arrays=list(pick), f0=float(fc.get('f0') or ds[0]['f0']), score=float(sum(d['score'] for d in ds)),
                            n=len(ds), dets=ds, match=None, p_drone=lc._mean([d.get('p_drone') for d in ds]),
                            level_db=float(np.mean([d['level_db'] for d in ds])), p=p, sigma_m=sr, quality=q,
                            u=(p - o) / np.linalg.norm(p - o), locked=True))
        return out

    # ---------------------------------------------------------- all arrays
    def process(self, blocks, t=0.0, focus=None):
        t0 = time.perf_counter()
        names = [n for n in self.names if n in blocks]
        sts = {s['n']: s for s in self.pool.map(lambda n: self.array_stage(n, blocks[n]), names)}
        dets, gated = {}, 0
        for n, st in sts.items():
            dets[n] = []
            if self.force_all:
                continue
            for fi in self.candidates(st):
                d = self.localise(st, fi)
                d.update(array=n, f0=float(self.hd.f0[fi]), score=float(st['z'][fi]))
                d['p_drone'] = self.clf.p(d)
                # the elevation seen from this array; road traffic sits low -> gate it out
                if d['elev'] < self.el_gate and not self.collect_all:
                    gated += 1
                    continue
                dets[n].append(d)
            if focus and not self.force_all:
                dets[n] += self.focus_dets(st, focus, dets[n])
        if self.node:
            targets = lc.associate_node(dets, explained=explained, normals=self.normals)
        else:
            targets = lc.associate(dets, self.centers, explained=explained, require_two=self.require_two)
        if focus:
            targets += self.lock_fix(dets, focus, targets)
        echoes = []
        if self.echo_suppress and len(targets) > 1:
            targets, echoes = lc.suppress_echoes(targets, focus)
        for tg in targets:
            if tg['p'] is None and self.sig.get('harm_level_db') is not None:
                tg['range_loud'] = range_from_level(tg['level_db'], self.sig['harm_level_db'],
                                                    self.sig.get('ref_range', 15.0), 1000.0,
                                                    self.layout.get('temp_c', 25), self.layout.get('humidity_pct', 60))
        # spectrum for display: strongest detection, else the most drone-like beam of the loudest array
        spec = None
        alld = [d for v in dets.values() for d in v]
        if alld:
            d = max(alld, key=lambda q: q['score'])
            spec = dict(E=sts[d['array']]['E'][:, d['coarse_k']], f0=d['f0'],
                        src='%s beam %.0f° / %.0f°' % (d['array'], d['bearing'], d['elev']))
        elif sts:
            n = max(sts, key=lambda q: float(sts[q]['z'].max()))
            fi = int(np.argmax(sts[n]['z']))
            j = int(np.argmax(sts[n]['S'][fi]))
            spec = dict(E=sts[n]['E'][:, j], f0=float(self.hd.f0[fi]), src='most drone-like beam of %s' % n)
        bpf = {}
        for n, st in sts.items():
            i = int(np.argmax(st['z']))
            f = float(self.hd.f0[i])
            bpf[n] = dict(f0=f, z=float(st['z'][i]))
        return dict(t=t, sts=sts, dets=dets, targets=targets, gated=gated, spec=spec, bpf=bpf, echoes=len(echoes),
                    zmax={n: float(s['z'].max()) for n, s in sts.items()},
                    levels={n: s['level'] for n, s in sts.items()},
                    G={n: s['G'] for n, s in sts.items()}, t_total=time.perf_counter() - t0)
