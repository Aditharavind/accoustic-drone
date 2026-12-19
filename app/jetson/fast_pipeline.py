"""
Adaptive, low-latency detection pipeline.

Every frame (default every 0.25 s, 0.5 s window):
  WATCH  (all plates, cheap): 10 wide sector beams per plate -> harmonic-comb strength -> z per plate.
  FOCUS  (only plates that need it, expensive): full direction grid + localisation, exactly as DetectorPipeline.
         A plate is focused when
           * its WATCH z >= wake_factor * threshold       ("wake")
           * it faces a current track                      ("track")
           * it is its turn in the slow round-robin scan   ("scan", catches very weak targets)
           * background learning is running               ("learn", all plates)
So with no drone almost nothing is computed, and with one drone only the plate facing it does the heavy work.

Speed profiles (latency <-> range):
  fast      0.5 s window, update 0.25 s, averaging 0.75 s, tracks confirm after 2 hits   (~0.6-1 s to alarm)
  balanced  0.5 s window, update 0.25 s, averaging 1.5 s                                   (~1-1.5 s)
  long      1.0 s window, update 0.5 s,  averaging 2.5 s, confirm after 3 hits (old mode, max range, ~3 s)
"""
import math, time
import numpy as np
from drone_core import FS, Beamformer, mic_positions, unit_vec
from pipeline import DetectorPipeline, BG_MODEL_PATH, _ang, explained

PROFILES = {
    'fast':     dict(win=8000, hop=4000, tau=0.75, confirm=2, scan_every=8, nfft=2048),
    'balanced': dict(win=8000, hop=4000, tau=1.5, confirm=2, scan_every=6, nfft=2048),
    'long':     dict(win=16000, hop=8000, tau=2.5, confirm=3, scan_every=3, nfft=4096),
}
SNAP_HOP = 1024
N_PROF = 24              # harmonic profile: tonal excess at k * f0/2, k = 1..24 (shaft-rate comb)


def harmonic_profile(E, fb, f0):
    """Drone 'fingerprint': how strong each multiple of f0/2 is (dB above floor, clipped 0..20).
    Pitch-normalised, so drones of the same type match even at different rpm."""
    df = fb[1] - fb[0]
    out = np.zeros(N_PROF, np.float32)
    for k in range(1, N_PROF + 1):
        f = k * f0 / 2.0
        i = int(round((f - fb[0]) / df))
        if 1 <= i < len(fb) - 1:
            out[k - 1] = np.clip(E[i - 1:i + 2].max(), 0, 20)
    return out


def profile_match(p, template):
    """Cosine similarity (0..1) between a profile and the learned drone template."""
    m = (p > 0) | (template > 0)
    if m.sum() < 3:
        return 0.0
    a, b = p[m], template[m]
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))          # snapshot hop inside the window (nfft/2 is used when larger)


class FastPipeline(DetectorPipeline):
    def __init__(self, calib, profile='fast', bg_path=BG_MODEL_PATH, **kw):
        p = PROFILES[profile]
        self.profile = profile
        self.win, self.hop, self.confirm, self.scan_every = p['win'], p['hop'], p['confirm'], p['scan_every']
        self.bgw = None
        super().__init__(calib, integ_tau=p['tau'], bg_path=None, nfft=p['nfft'], **kw)
        self.hd.fast_floor = True
        self.snap_hop = max(SNAP_HOP, p['nfft'] // 2)
        self.hop_s = self.hop / FS
        # ---- watch beams: 5 azimuth sectors x 2-3 elevations per plate
        el_min = kw.get('el_min', -6.0)
        els = [0.0, 25.0] + ([-25.0] if el_min < -20 else [])
        self.bfw = {}
        for n in self.plates:
            pl = calib['plates'][n]
            face = pl['facing_deg'] + pl.get('yaw_offset_deg', 0.0)
            az = np.array([face + r for r in (-54, -27, 0, 27, 54) for _ in els]) % 360
            el = np.array([e for _ in range(5) for e in els])
            bf = Beamformer(mic_positions(calib, n), unit_vec(az, el), calib['speed_of_sound'], self.bf[n].nfft,
                            self.fb[0], self.fb[-1])
            self.steering(bf)
            self.bfw[n] = bf
        self.load_bg(bg_path)
        self.wake_factor = 0.6
        self.camera = False                    # acoustic camera: compute every plate, map ALL sound sources
        sig = calib.get('signature') or {}
        self.template = np.array(sig['profile'], np.float32) if sig.get('profile') else None
        self.focus_dirs = []
        self.force_all = False
        self.frame = 0
        self.wstate = {}
        self.was_active = set()

    # ------------------------------------------------------------ background (full + watch statistics)
    def load_bg(self, path):
        self.bgw, self.bg_mode = None, None
        if not hasattr(self, 'bfw'):
            return False
        ok = super().load_bg(path)
        if ok:
            m = np.load(path)
            self.bg_mode = str(m['mode']) if 'mode' in m.files else 'long'
            if all(n + '_wmu' in m.files for n in self.plates):
                self.bgw = {n: [m[n + '_wmu'].astype(np.float32), np.maximum(m[n + '_wsd'], 0.05).astype(np.float32)]
                            for n in self.plates}
        return ok

    @property
    def bg_matches(self):
        return self.bg_loaded and self.bgw is not None and self.bg_mode == self.profile

    def reset(self):
        super().reset()
        self.wstate = {}
        self.was_active = set()

    # ------------------------------------------------------------ stages
    def _ema(self, store, key, P, fresh=False):
        a = math.exp(-self.hop_s / self.integ_tau) if self.integ_tau > 0 else 0.0
        Pa = store.get(key)
        Pa = P if (Pa is None or fresh) else a * Pa + (1 - a) * P
        store[key] = Pa
        return Pa

    def watch_stage(self, n, x):
        X = self.bf[n].snapshots(x, self.snap_hop)
        Pw = self._ema(self.wstate, n, self.beam_power(self.bfw[n], X))
        Sw, Ew = self.comb_matrix(Pw)
        Gw = Sw.max(1)
        if self.bgw is not None:
            mu, sd = self.bgw[n]
            zw = (Gw - mu) / sd
        else:                                             # no watch statistics yet: use the full ones
            mu, sd = self.bg[n]
            zw = (Gw - mu) / sd
        return dict(n=n, X=X, Gw=Gw, zw=zw, Sw=Sw, Ew=Ew, Pw=Pw)

    def full_stage(self, n, X):
        P = self._ema(self.state, n, self.beam_power(self.bf[n], X), fresh=n not in self.was_active)
        S, E = self.comb_matrix(P)
        G = S.max(1)
        mu, sd = self.bg[n]
        return dict(n=n, X=X, P=P, S=S, E=E, G=G, z=(G - mu) / sd)

    def owner_of(self, u):
        return max(self.plates, key=lambda n: float(self.bfw[n].uv.mean(0) @ u))

    # ------------------------------------------------------------ main
    def process(self, blocks, t=0.0):
        t0 = time.perf_counter()
        names = [n for n in blocks if n in self.bf]
        ws = {w['n']: w for w in self.pool.map(lambda n: self.watch_stage(n, blocks[n]), names)}
        t_watch = time.perf_counter() - t0

        active = {}
        thr_w = self.wake_factor * self.threshold
        if self.force_all or self.camera:
            active = {n: ('learn' if self.force_all else 'camera') for n in names}
        else:
            # wake the loudest plate; another plate only if it hears a DIFFERENT pitch (= another drone),
            # because a loud drone leaks into every plate with the same pitch
            woke = sorted((n for n in names if float(ws[n]['zw'].max()) >= thr_w),
                          key=lambda n: -float(ws[n]['zw'].max()))
            woke_f0 = []
            for n in woke:
                f0 = float(self.hd.f0[int(np.argmax(ws[n]['zw']))])
                if all(explained(f0, g) < 0.5 and explained(g, f0) < 0.5 and abs(f0 / g - 1) > 0.07
                       for g in woke_f0):
                    active[n] = 'wake'
                    woke_f0.append(f0)
        for az, el in self.focus_dirs:
            o = self.owner_of(unit_vec(az, el))
            if o in names:
                active.setdefault(o, 'track')
        if self.scan_every and self.frame % self.scan_every == 0 and names:
            active.setdefault(names[(self.frame // self.scan_every) % len(names)], 'scan')
        self.frame += 1

        sts = {s['n']: s for s in self.pool.map(lambda n: self.full_stage(n, ws[n]['X']), list(active))}
        self.was_active = set(active)

        def cands_of(st):
            out = []
            for fi in self.candidates(st):
                c = self.localise(st, fi)
                c.update(plate=st['n'], f0=float(self.hd.f0[fi]), score=float(st['z'][fi]), fi=int(fi))
                out.append(c)
            return out

        cands = [c for st in sts.values() for c in cands_of(st)]
        # the plate FACING each candidate must be computed too (on demand) - it confirms the candidate AND
        # contributes its own, better localised detection (leakage makes the wrong plate wake up first)
        for _ in range(2):
            need = {self.owner_of(unit_vec(c['az'], c['el'])) for c in cands} - set(sts)
            need &= set(names)
            if not need:
                break
            for o in need:
                sts[o] = self.full_stage(o, ws[o]['X'])
                active[o] = 'confirm'
                self.was_active.add(o)
                cands += cands_of(sts[o])
        all_sts = list(sts.values())
        keep = [c for c in cands if self.confirmed_by_owner(c, all_sts)]
        dets = self.merge(keep)

        heat = np.zeros(self.nd, np.float32)
        for n in names:
            sel = self.sel[n]
            if n in sts:
                mu, sd = self.bg[n]
                zd = ((sts[n]['S'] - mu[:, None]) / sd[:, None]).max(0)
                heat[sel] = np.maximum(heat[sel], np.clip(zd, 0, None) * 0.35)
            else:
                heat[sel] = np.maximum(heat[sel], max(0.0, float(ws[n]['zw'].max())) * 0.15)
        for d in dets:
            sel = self.sel[d['plate']]
            heat[sel] = np.maximum(heat[sel], d['score'] * d['L'] ** 6)
        zmax = {n: float(sts[n]['z'].max()) if n in sts else float(ws[n]['zw'].max()) for n in names}

        # drone identification: fingerprint of each detection vs the template learned from YOUR recordings
        for d in dets:
            st = sts[d['plate']]
            j = int(np.where(self.sel[d['plate']] == d['coarse_k'])[0][0])
            d['profile'] = harmonic_profile(st['E'][:, j], self.fb, d['f0'])
            d['match'] = profile_match(d['profile'], self.template) if self.template is not None else None

        # acoustic camera: broadband loudness of every computed beam (dB above the median beam)
        bb, loudest = None, None
        if sts:
            bb = np.full(self.nd, np.nan, np.float32)
            for n, st in sts.items():
                v = 10 * np.log10(st['P'].mean(0) + 1e-12)
                bb[self.sel[n]] = np.fmax(bb[self.sel[n]], v)
            ok = ~np.isnan(bb)
            bb[ok] -= np.median(bb[ok])
            k = int(np.nanargmax(bb))
            loudest = dict(az=float(self.az[k]), el=float(self.el[k]), db=float(bb[k]))

        # diagnostic spectrum (always available): drone beam if detected, else the most 'drone-like' watch beam
        if dets:
            d = dets[0]
            st = sts[d['plate']]
            j = int(np.where(self.sel[d['plate']] == d['coarse_k'])[0][0])
            spec = dict(E=st['E'][:, j], f0=d['f0'], src='drone beam %s %.0f/%.0f deg' % (d['plate'], d['az'], d['el']))
        else:
            n = max(names, key=lambda q: float(ws[q]['zw'].max()))
            fi = int(np.argmax(ws[n]['zw']))
            b = int(np.argmax(ws[n]['Sw'][fi]))
            spec = dict(E=ws[n]['Ew'][:, b], f0=float(self.hd.f0[fi]), src='strongest sector beam of %s' % n)
        return dict(t=t, z=heat, dets=dets, sts=sts, zmax=zmax, names=names, active=active,
                    Gw={n: ws[n]['Gw'] for n in names}, t_watch=t_watch, t_total=time.perf_counter() - t0,
                    bb=bb, loudest=loudest, spec=spec)

    @staticmethod
    def bg_from_learning(G, Gw, mode):
        out = DetectorPipeline.bg_from_G(G)
        w = DetectorPipeline.bg_from_G(Gw)
        for k, v in w.items():
            out[k.replace('_mu', '_wmu').replace('_sd', '_wsd')] = v
        out['mode'] = np.array(mode)
        return out
