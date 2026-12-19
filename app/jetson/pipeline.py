"""
Detection pipeline (all plates).

Per plate:  raw 128 ch -> beam spectra on a coarse direction grid -> harmonic-comb strength G(f0)
            (best direction) -> z(f0) against the learned SITE BACKGROUND (per plate, per f0; steady
            site tones/hum are learned and ignored = the noise cancellation)
            -> candidate drones (distinct f0) -> direction from the harmonic bins (coarse, then 2 deg refine)
All plates: seam merge + front/back ghost removal -> detections (az, el, z, f0, level, est. range).
"""
import os, math
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from drone_core import (HERE, PLATES, Beamformer, HarmonicDetector, direction_grid, unit_vec, wrap180,
                        mic_positions, plate_axes, air_absorption_db_per_m)

BG_MODEL_PATH = os.path.join(HERE, 'background_model.npz')


def range_from_level(level_db, ref_level_db, ref_range=15.0, f_eff=1000.0, temp_c=30.0, rh=60.0):
    """Range at which a source heard at ref_level_db from ref_range is heard at level_db
    (spherical spreading + air absorption at f_eff)."""
    a = float(air_absorption_db_per_m(f_eff, temp_c, rh))
    R = np.geomspace(1, 5000, 4000)
    pred = ref_level_db - 20 * np.log10(R / ref_range) - a * (R - ref_range)
    return float(R[np.argmin(np.abs(pred - level_db))])


def harm_bins(f0, fb, df, fmin, n=40):
    h = f0 * np.arange(1, n + 1)
    h = h[(h >= max(fmin, fb[0])) & (h <= fb[-1])]
    return np.round((h - fb[0]) / df).astype(int)


def explained(f_cand, f_strong, fmin=300.0, fmax=3200.0, tol=0.015):
    """Fraction of the harmonics of f_cand (in band) that coincide with the comb of a stronger source
    (its f0 and its half = shaft-rate comb). > ~0.5 means the candidate is the same sound."""
    h = f_cand * np.arange(1, 60)
    h = h[(h >= fmin) & (h <= fmax)]
    if not len(h):
        return 0.0
    base = f_strong / 2.0
    d = np.abs(h / base - np.round(h / base)) * base / h
    return float(np.mean(d < tol))


def _ang(u, v):
    return math.degrees(math.acos(float(np.clip(u @ v, -1, 1))))


class DetectorPipeline:
    def __init__(self, calib, plates=PLATES, az_step=5.0, el_min=-6.0, el_max=54.0, el_step=6.0,
                 fmin=300.0, fmax=3200.0, nfft=4096, half_fov=72.0, bg_path=BG_MODEL_PATH, precompute=True, integ_tau=2.5):
        self.calib = calib
        self.az, self.el, self.shape = direction_grid(az_step, el_min, el_max, el_step)
        self.uv = unit_vec(self.az, self.el)
        self.nd = len(self.az)
        self.el_lim = (el_min, 85.0)
        self.bf, self.sel = {}, {}
        for n in plates:
            face = calib['plates'][n]['facing_deg']
            s = np.where(np.abs(wrap180(self.az - face)) <= half_fov)[0]
            self.sel[n] = s
            self.bf[n] = Beamformer(mic_positions(calib, n), self.uv[s], calib['speed_of_sound'], nfft, fmin, fmax)
        self.fb = next(iter(self.bf.values())).fb
        self.hd = HarmonicDetector(self.fb)
        self.nf0 = len(self.hd.f0)
        det = calib.get('detector') or {}
        self.threshold = det.get('threshold', 6.0)
        self.sig = calib.get('signature') or {}
        self.plates = list(plates)
        self.load_bg(bg_path)
        self.adapt = 0.0
        self.integ_tau = integ_tau                   # s: beam spectra are averaged over this time
        self.hop_s = 0.5
        self.state = {}
        self.pool = ThreadPoolExecutor(max(1, len(plates)))
        if precompute:
            for bf in self.bf.values():
                self.steering(bf)

    # ---------------------------------------------------------- per plate
    @staticmethod
    def steering(bf):
        """Precomputed conj steering matrices (F, D, M) complex64 (~250 MB per plate) -> pure matmul."""
        if getattr(bf, 'A', None) is None:
            F = len(bf.fb)
            A = np.empty((F, len(bf.uv), bf.pos.shape[0]), np.complex64)
            cur = bf.start.copy()
            for k0 in range(0, F, bf.chunk):
                k1 = min(F, k0 + bf.chunk)
                A[k0:k1] = (cur.astype(np.complex64)[None] * bf.pow_tab[:k1 - k0]).conj()
                cur = cur * bf.chunk_step
                cur /= np.abs(cur)
            bf.A = A
        return bf.A

    @staticmethod
    def beam_power(bf, X):
        T, F, M = X.shape
        Xt = np.ascontiguousarray(X.transpose(1, 2, 0))
        if getattr(bf, 'A', None) is not None:
            B = np.matmul(bf.A, Xt)
            return ((B.real ** 2 + B.imag ** 2).mean(2) / (M * M)).astype(np.float32)
        P = np.empty((F, len(bf.uv)), np.float32)
        cur = bf.start.copy()
        for k0 in range(0, F, bf.chunk):
            k1 = min(F, k0 + bf.chunk)
            A = (cur.astype(np.complex64)[None] * bf.pow_tab[:k1 - k0]).conj()
            B = np.matmul(A, Xt[k0:k1])
            P[k0:k1] = (B.real ** 2 + B.imag ** 2).mean(2) / (M * M)
            cur = cur * bf.chunk_step
            cur /= np.abs(cur)
        return P

    def comb_matrix(self, P):
        """S (n_f0, D): mean clipped tonal excess over the harmonics of each f0, for every beam."""
        E = self.hd.tonal_excess(P)
        Em = np.maximum(np.maximum(E, np.roll(E, 1, 0)), np.roll(E, -1, 0))
        Ec = np.clip(Em, 0, 15)
        return (Ec[self.hd.idx] * self.hd.msk[:, :, None]).sum(1) / self.hd.nh[:, None], E

    def plate_stage(self, n, x):
        bf = self.bf[n]
        X = bf.snapshots(x)
        P = self.beam_power(bf, X)
        if self.integ_tau > 0:                       # drones are steady, wind/bird spikes are not
            a = math.exp(-self.hop_s / self.integ_tau)
            Pa = self.state.get(n)
            Pa = P if Pa is None else a * Pa + (1 - a) * P
            self.state[n] = Pa
            P = Pa
        S, E = self.comb_matrix(P)
        G = S.max(1)
        mu, sd = self.bg[n]
        return dict(n=n, X=X, P=P, S=S, E=E, G=G, z=(G - mu) / sd)

    def load_bg(self, path):
        """Load a site background model (per plate, per f0 mean/spread). None/missing -> untrained."""
        self.bg = {n: [np.zeros(self.nf0, np.float32), np.ones(self.nf0, np.float32)] for n in self.plates}
        self.bg_loaded, self.bg_path = False, path
        if path and os.path.exists(path):
            m = np.load(path)
            for n in self.plates:
                if n + '_mu' in m.files and m[n + '_mu'].shape == (self.nf0,):
                    self.bg[n] = [m[n + '_mu'].astype(np.float32),
                                  np.maximum(m[n + '_sd'], 0.05).astype(np.float32)]
                    self.bg_loaded = True
        return self.bg_loaded

    @staticmethod
    def bg_from_G(G):
        """G: dict plate -> list of G vectors (comb strength per f0) -> model arrays."""
        out = {}
        for n, g in G.items():
            g = np.array(g)
            sd = g.std(0)
            out[n + '_mu'] = g.mean(0).astype(np.float32)
            out[n + '_sd'] = np.maximum(sd, np.percentile(sd, 25)).astype(np.float32)
        return out

    def reset(self):
        """Call when the input jumps (new recording / new scene)."""
        self.state = {}

    def candidates(self, st, max_c=3):
        """Distinct f0 peaks of z(f0) above threshold (not harmonically related to a stronger one)."""
        z, f0 = st['z'], self.hd.f0
        out = []
        for i in np.argsort(-z):
            if z[i] < self.threshold or len(out) >= max_c:
                break
            if all(explained(f0[i], f0[j]) < 0.5 and explained(f0[j], f0[i]) < 0.5 for j in out):
                out.append(i)
        return out

    def localise(self, st, fi):
        n, bf = st['n'], self.bf[st['n']]
        f0 = self.hd.f0[fi]
        hk = harm_bins(f0, self.fb, self.hd.df, 450.0)
        if len(hk) < 2:
            hk = harm_bins(f0, self.fb, self.hd.df, self.fb[0])
        P = st['P']
        nb = len(P)
        Ph = np.maximum(np.maximum(P[hk], P[np.clip(hk + 1, 0, nb - 1)]), P[np.clip(hk - 1, 0, nb - 1)])
        L = (Ph / Ph.max(1, keepdims=True)).mean(0)          # every harmonic counts equally
        k = self.sel[n][int(np.argmax(L))]
        a0, e0 = self.az[k], self.el[k]
        A, Eg = np.meshgrid(np.arange(-8, 8.1, 2), np.arange(-8, 8.1, 2))
        az_f = (a0 + A.ravel()) % 360
        el_f = np.clip(e0 + Eg.ravel(), self.el_lim[0], self.el_lim[1])
        u = unit_vec(az_f, el_f)
        X = st['X']
        kk = np.unique(np.concatenate([hk - 1, hk, hk + 1]))
        kk = kk[(kk >= 0) & (kk < X.shape[1])]
        tau = u @ (bf.pos - bf.pos.mean(0)).T / bf.c
        ph = np.exp(-2j * np.pi * bf.fb[kk][:, None, None] * tau[None]).astype(np.complex64)
        B = np.einsum('kdm,tkm->kdt', ph, X[:, kk])
        Pf = (np.abs(B) ** 2).mean(2) / (bf.pos.shape[0] ** 2)
        Lf = (Pf / Pf.max(1, keepdims=True)).mean(0)
        jf = int(np.argmax(Lf))
        lvl = 10 * np.log10(Pf[np.isin(kk, hk), jf].sum() + 1e-12)
        return dict(az=float(az_f[jf]), el=float(el_f[jf]), coarse_k=int(k), L=L, level_db=float(lvl))

    # ---------------------------------------------------------- all plates
    def process(self, blocks, t=0.0):
        names = [n for n in blocks if n in self.bf]
        sts = list(self.pool.map(lambda n: self.plate_stage(n, blocks[n]), names))
        cands = []
        for st in sts:
            for fi in self.candidates(st):
                c = self.localise(st, fi)
                c.update(plate=st['n'], f0=float(self.hd.f0[fi]), score=float(st['z'][fi]), fi=int(fi))
                cands.append(c)
        cands = [c for c in cands if self.confirmed_by_owner(c, sts)]
        dets = self.merge(cands)
        heat = np.zeros(self.nd, np.float32)
        for st in sts:
            mu, sd = self.bg[st['n']]
            zd = ((st['S'] - mu[:, None]) / sd[:, None]).max(0)
            sel = self.sel[st['n']]
            heat[sel] = np.maximum(heat[sel], np.clip(zd, 0, None) * 0.35)
        for d in dets:
            sel = self.sel[d['plate']]
            heat[sel] = np.maximum(heat[sel], d['score'] * d['L'] ** 6)
        if self.adapt > 0:
            for st in sts:
                mu, sd = self.bg[st['n']]
                q = st['z'] < self.threshold
                a = self.adapt
                mu[q] = (1 - a) * mu[q] + a * st['G'][q]
                sd[q] = np.maximum(np.sqrt((1 - a) * sd[q] ** 2 + a * (st['G'][q] - mu[q]) ** 2), 0.05)
        zmax = {st['n']: float(st['z'].max()) for st in sts}
        return dict(t=t, z=heat, dets=dets, sts={st['n']: st for st in sts}, zmax=zmax, names=names)

    same_f0_ratio = 0.75      # a 2nd target with the same pitch must be at least this strong (z ratio)

    def confirmed_by_owner(self, c, sts):
        """The plate that FACES the detected direction must hear the same pitch there too.
        A loud source behind/beside a plate leaks into it and is mislocated at its field-of-view edge."""
        u = unit_vec(c['az'], c['el'])
        by = {st['n']: st for st in sts}
        owner = max(by, key=lambda n: plate_axes(self.calib['plates'][n]['facing_deg'])[0] @ u)
        if owner == c['plate']:
            return True
        st = by[owner]
        j = int(np.argmax(self.uv[self.sel[owner]] @ u))
        mu, sd = self.bg[owner]
        fi = c['fi']
        lo, hi = max(0, fi - 4), fi + 5                      # tolerate small f0 differences
        zq = float(((st['S'][lo:hi, j] - mu[lo:hi]) / sd[lo:hi]).max())
        if zq < max(self.threshold, 0.5 * c['score']):
            return False
        loc = self.localise(st, fi)                          # owner must ALSO place the sound there
        if _ang(unit_vec(loc['az'], loc['el']), u) >= 25:
            return False
        # the facing plate localises better than a plate hearing it at its edge: take its position
        c.update(az=loc['az'], el=loc['el'], L=loc['L'], coarse_k=loc['coarse_k'], plate=owner,
                 level_db=loc['level_db'])
        return True

    def merge(self, cands):
        """One sound source = one pitch (f0). A loud drone is heard by ALL plates (side lobes, the back of
        the plates, wall reflections), so every plate reports it in its own direction. Candidates with the
        same / harmonic f0 are grouped and only the strongest is kept, unless another one is almost as
        strong AND far away (a genuine second drone of the same type)."""
        keep = []
        for c in sorted(cands, key=lambda c: -c['score']):
            u = unit_vec(c['az'], c['el'])
            nrm = plate_axes(self.calib['plates'][c['plate']]['facing_deg'])[0]
            um = u - 2 * (u @ nrm) * nrm                     # mirror image behind this plate
            drop = False
            for k in keep:
                r = k['f0'] / c['f0']
                same_f0 = (any(abs(r / q - 1) < 0.07 for q in (1.0, 2.0, 0.5)) or
                           explained(c['f0'], k['f0']) >= 0.5 or explained(k['f0'], c['f0']) >= 0.5)
                if not same_f0:
                    continue
                uk = unit_vec(k['az'], k['el'])
                if _ang(uk, um) < 35 or _ang(uk, u) < 12:     # ghost of a stronger detection / seam duplicate
                    drop = True
                if c['score'] < self.same_f0_ratio * k['score'] or _ang(uk, u) < 40:
                    drop = True                              # leakage of the same source into another plate
            if any(_ang(unit_vec(k['az'], k['el']), u) < 15 for k in keep):
                drop = True                                  # one target per direction
            if not drop:
                if self.sig.get('harm_level_db') is not None:
                    c['range_est'] = range_from_level(c['level_db'], self.sig['harm_level_db'],
                                                      self.sig.get('ref_range', 15.0), 1000.0,
                                                      self.calib['temp_c'], self.calib['humidity_pct'])
                keep.append(c)
        return keep

    def beam_spectrum(self, res, det):
        st = res['sts'][det['plate']]
        j = int(np.where(self.sel[det['plate']] == det['coarse_k'])[0][0])
        return self.fb, st['E'][:, j], st['P'][:, j]
