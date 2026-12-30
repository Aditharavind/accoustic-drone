"""SkyEar 9 Adaptive Spatial Noise Filter & 4-State Kalman 3D Tracker (NF v3 engine).

Integrates the Simulink NF v3 spatial-subspace cancellation and Kalman tracking algorithm
cleanly into SkyEar 9 alongside the 12-lakh LRNet v4 + 8,640-permutation drone bank:
  1. Per-plate spectral background whitening (HarmonicComb, 20-4400 Hz, transient guard).
  2. Per-plate Rank-3 SVD spatial subspace noise cancellation (BeamformNF, 300-4400 Hz,
     16 Hz subbands, freezes drone harmonic bands while tracked, unfreezes fixed machines
     after 120 s, updates 1 plate per hop for real-time Jetson Orin Nano performance).
  3. 2-second memory beam map + 4-state constant-velocity Kalman tracker (az, az_dot, el,
     el_dot) with 20/15 deg innovation gates and 3 s coasting through dropouts.
  4. Persistent site noise profile (settings/nf_site_profile.npz) keyed by array layout hash.

Respects SkyEar's configured array layout (array_layout.py) and live air temperature c(T).
"""
import hashlib
import json
import math
from pathlib import Path
import platform
import numpy as np

BOARDS = ("A8", "B2", "C9")
ROOT = Path(__file__).resolve().parent
SITE_PROFILE_PATH = ROOT / "settings" / "nf_site_profile.npz"

STATUS_NAMES = {
    0: "NO_TONE",
    1: "SEARCHING",
    2: "ACQUIRING",
    3: "TRACKING",
    4: "COASTING",
    5: "LEARNING",
}


def _movmedian21(p):
    n = p.size
    pad = np.full(n + 20, np.nan, dtype=np.float64)
    pad[10:10 + n] = p
    return np.nanmedian(np.lib.stride_tricks.sliding_window_view(pad, 21), axis=1)


def _layout_hash(layout):
    raw = json.dumps(layout or {}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def clear_saved_site(path=SITE_PROFILE_PATH):
    p = Path(path)
    if p.exists():
        p.unlink()
        return True
    return False


class NFTracker:
    """Rank-3 SVD spatial noise canceller + harmonic beamformer + 4-state Kalman 3D tracker."""

    K = 3               # Rank-3 spatial noise subspace per 16 Hz band per plate
    BW = 4              # 4 bins @ 4 Hz = 16 Hz subband width
    STARTUP_S = 10.0    # Initial quiet-site learning duration when no saved profile exists
    TAU_S = 20.0        # Slow background adaptation time constant (s)
    JUMP_DB = 6.0       # Sudden broadband transient guard (dB)
    HOLD_S = 60.0       # Dropout freeze hold before re-adapting drone bands (s)
    PROTECT_MAX_S = 120.0
    COAST_MAX_S = 3.0   # Kalman coast duration through brief signal gaps (s)
    GATE_AZ = 20.0
    GATE_EL = 15.0
    NOV_MIN = 1.32
    BASE_TAU = 30.0
    BASE_WARM = 10      # 10 hops @ 0.5 s = 5 s baseline warm-up
    QACC = 4.0
    RMEAS = 3.0

    def __init__(self, temperature=32.0, layout=None, fs=16000, frame_samples=4000,
                 hop_s=0.5, az_step=None, el_step=None, profile_path=SITE_PROFILE_PATH):
        from sound_direction import array_geometry
        is_arm64 = platform.machine().lower() in ("aarch64", "arm64")
        if az_step is None:
            az_step = 10.0 if is_arm64 else 5.0
        if el_step is None:
            el_step = 10.0 if is_arm64 else 5.0
        self.temperature = float(temperature)
        self.layout = layout
        self.layout_key = _layout_hash(layout)
        self.profile_path = Path(profile_path) if profile_path is not None else None
        self.fs = float(fs)
        self.N = int(frame_samples)
        self.Ts = float(hop_s)
        self.df = self.fs / self.N
        self.nb = self.N // 2 + 1
        self.f = np.arange(self.nb, dtype=np.float64) * self.df
        self.F_LOW = 40.0
        self.F_HIGH = min(4400.0, 0.45 * self.fs)

        # Harmonic comb candidates (40..700 Hz @ 1 Hz, 702..1600 Hz @ 2 Hz)
        self.cands = np.concatenate([
            np.arange(40.0, 700.01, 1.0, dtype=np.float64),
            np.arange(702.0, 1600.01, 2.0, dtype=np.float64),
        ])
        self.h = np.arange(1, 9, dtype=np.float64)
        fh = self.cands[:, None] * self.h[None, :]
        self.c_valid = fh <= self.F_HIGH
        self.c_b = np.rint(fh / self.df).astype(np.int32)
        self.c_den = np.maximum((self.c_valid / np.sqrt(self.h)[None, :]).sum(1), 1e-12)
        self.win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(self.N) / (self.N - 1))).astype(np.float32)

        # SkyEar geometry convention: X forward, Y right, Z up -> azimuth clockwise from forward (+X)
        positions, speed = array_geometry(self.temperature, layout)
        self.speed = float(speed)
        self.AZ = np.arange(0.0, 360.0, float(az_step), dtype=np.float64)
        self.EL = np.arange(-15.0, 85.1, float(el_step), dtype=np.float64)
        self.nA, self.nE = self.AZ.size, self.EL.size
        ia, ie = np.meshgrid(np.arange(self.nA), np.arange(self.nE), indexing="ij")
        ia, ie = ia.ravel(), ie.ravel()
        az_r, el_r = np.deg2rad(self.AZ[ia]), np.deg2rad(self.EL[ie])
        # Unit vectors in SkyEar convention (X forward = cos(az), Y right = sin(az), Z up = sin(el))
        self.U = np.stack([
            np.cos(el_r) * np.cos(az_r),
            np.cos(el_r) * np.sin(az_r),
            np.sin(el_r),
        ], axis=1).astype(np.float32)
        self.cos35 = math.cos(math.radians(35.0))
        self.cos20 = math.cos(math.radians(20.0))
        self.cos3 = math.cos(math.radians(3.0))

        self.TAU = []
        for name in BOARDS:
            xyz = np.asarray(positions[name], dtype=np.float32)  # (128, 3), already centered per plate
            self.TAU.append(((self.U @ xyz.T) / self.speed).astype(np.float32))  # (G, 128)

        # SVD spatial noise subbands: 300..F_HIGH Hz in 16 Hz bands
        self.b0 = int(round(300.0 / self.df))
        self.nband = max(1, int((int(round(self.F_HIGH / self.df)) - self.b0) // self.BW))
        self.b1 = self.b0 + self.nband * self.BW

        self._reset_state()
        self._try_load_site()

    def _reset_state(self):
        self.logbg = np.zeros((self.nb, 3), dtype=np.float64)
        self.nlearn_c = 0
        self.nfr = 0
        self.elog = 0.0
        self.ntr = 0
        self.since = 1e9
        self.V = np.zeros((3, self.nband, 128, self.K), dtype=np.complex64)
        self.S = np.zeros((3, self.nband, self.K), dtype=np.float32)
        self.nlearn_b = 0
        self.step_n = 0
        self.still_s = 0.0
        self.last_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.lastH = []
        self.lost_s = 1e9
        self.site_loaded = False
        self.manual_learn_left = 0
        self.manual_mode = False
        self.base_warm_target = self.BASE_WARM
        self.save_after_learn = False
        self.end = None
        self.reset_track()

    def reset_track(self):
        self.ACC = np.zeros((self.nE, self.nA), dtype=np.float64)
        self.BASE = np.zeros((self.nE, self.nA), dtype=np.float64)
        self.nbase = 0
        self.ntone = 0
        self.hist = np.zeros(8, dtype=np.float64)
        self.x = np.zeros(4, dtype=np.float64)
        self.Pk = np.eye(4, dtype=np.float64)
        self.coast = 0.0
        self.confirmed = False
        self.last_az = 0.0
        self.last_el = 0.0
        self.status = 0

    def start_learning(self, duration_s=15.0, save=True):
        """Trigger fresh site noise learning: ~2/3 spectral+SVD learning, ~1/3 baseline map warm-up."""
        self.logbg[:] = 0.0
        self.nlearn_c = 0
        self.V[:] = 0.0
        self.S[:] = 0.0
        self.nlearn_b = 0
        self.site_loaded = False
        self.reset_track()
        total_hops = max(8, int(round(float(duration_s) / self.Ts)))
        self.manual_learn_left = max(4, (total_hops * 2) // 3)
        self.manual_mode = True
        self.base_warm_target = max(4, total_hops - self.manual_learn_left)
        self.save_after_learn = bool(save)

    def _try_load_site(self):
        if self.profile_path is None or not self.profile_path.is_file():
            return False
        try:
            with np.load(self.profile_path, allow_pickle=False) as d:
                if str(d["layout_key"].item()) != self.layout_key:
                    return False
                if d["logbg"].shape != self.logbg.shape or d["V"].shape != self.V.shape:
                    return False
                if d["BASE"].shape != self.BASE.shape:
                    return False
                self.logbg = d["logbg"].astype(np.float64)
                self.nlearn_c = int(d["nlearn_c"].item())
                self.V = d["V"].astype(np.complex64)
                self.S = d["S"].astype(np.float32)
                self.nlearn_b = int(d["nlearn_b"].item())
                self.BASE = d["BASE"].astype(np.float64)
                self.nbase = int(d["nbase"].item())
                self.ntone = int(d["ntone"].item())
                self.site_loaded = (self.nlearn_b >= 4)
                return self.site_loaded
        except Exception:
            return False

    def save_site(self):
        if self.profile_path is None or self.nlearn_b < 4:
            return False
        try:
            self.profile_path.parent.mkdir(parents=True, exist_ok=True)
            nbase_save = max(self.nbase, self.BASE_WARM + 1)
            self.nbase = nbase_save
            np.savez(
                self.profile_path,
                layout_key=np.array(self.layout_key),
                logbg=self.logbg.astype(np.float32),
                nlearn_c=np.array(self.nlearn_c, dtype=np.int32),
                V=self.V.astype(np.complex64),
                S=self.S.astype(np.float32),
                nlearn_b=np.array(self.nlearn_b, dtype=np.int32),
                BASE=self.BASE.astype(np.float32),
                nbase=np.array(nbase_save, dtype=np.int32),
                ntone=np.array(self.ntone, dtype=np.int32),
            )
            self.site_loaded = True
            return True
        except Exception:
            return False

    def process(self, blocks, end):
        """Process latest 3 x 128-channel audio blocks dict {'A8', 'B2', 'C9'}."""
        if not all(k in blocks for k in BOARDS):
            return dict(nf_status="NEED_ARRAYS", nf_tracked=False, nf_site_learned=self.nlearn_b >= 4)
        if self.end is not None and abs(end - self.end - self.Ts) > 0.05:
            self.reset_track()
        self.end = end
        self.nfr += 1
        self.step_n += 1

        # 1. Per-plate 250 ms FFT & spectral whitening
        F_plates = []
        Wp = np.zeros((self.nb, 3), dtype=np.float64)
        band = (self.f >= 300.0) & (self.f <= self.F_HIGH)
        e_tot = 0.0
        for p, name in enumerate(BOARDS):
            x = np.asarray(blocks[name][-self.N:], dtype=np.float32)
            x = x - x.mean(axis=0, keepdims=True)
            Fp = np.fft.rfft(x * self.win[:, None], axis=0).astype(np.complex64)  # (nb, 128)
            F_plates.append(Fp)
            Pp = (Fp.real * Fp.real + Fp.imag * Fp.imag).mean(axis=1).astype(np.float64)
            Wp[:, p] = Pp / np.maximum(_movmedian21(Pp), 1e-30)
            e_tot += float(Pp[band].sum())

        le = 10.0 * math.log10(max(e_tot, 1e-30))
        transient = (self.nfr > 4 and le - self.elog > self.JUMP_DB)
        self.ntr = self.ntr + 1 if transient else 0
        if self.ntr > int(round(1.0 / self.Ts)):
            self.elog = le
            self.ntr = 0
            transient = False
        if not transient:
            self.elog = le if self.nfr <= 4 else self.elog + (le - self.elog) * (1.0 - math.exp(-self.Ts / 3.0))

        # Learning mode: manual Learn Site button OR automatic first 10 s if no saved site exists
        if self.manual_mode:
            learning = self.manual_learn_left > 0
            if learning:
                self.manual_learn_left -= 1
        else:
            learning = (not self.site_loaded) and (self.nfr * self.Ts <= self.STARTUP_S)

        lw = np.log(np.maximum(Wp, 1e-6))
        if learning:
            self.nlearn_c += 1
            self.logbg += (lw - self.logbg) / float(self.nlearn_c)
        elif (not transient) and self.status < 2 and self.since > self.HOLD_S and self.nlearn_c > 0:
            self.logbg += (lw - self.logbg) * (1.0 - math.exp(-self.Ts / self.TAU_S))
        self.since = 0.0 if 2 <= self.status <= 4 else self.since + self.Ts

        if self.nlearn_c >= 4:
            Wp = Wp / np.maximum(np.exp(self.logbg), 1.0)
        whitened = np.median(Wp, axis=1)
        whitened[(self.f < self.F_LOW) | (self.f > self.F_HIGH)] = 0.0

        # 2. Vectorized harmonic comb search
        lo = np.clip(self.c_b - 1, 0, self.nb - 1)
        mid = np.clip(self.c_b, 0, self.nb - 1)
        hi = np.clip(self.c_b + 1, 0, self.nb - 1)
        v = np.maximum(np.maximum(whitened[lo], whitened[mid]), whitened[hi])
        term = np.log1p(np.minimum(np.maximum(v - 1.0, 0.0), 30.0)) / np.sqrt(self.h)[None, :]
        score = (term * self.c_valid).sum(axis=1) / self.c_den
        ib = int(np.argmax(score))
        smax = float(score[ib])
        f0_est = float(self.cands[ib])

        harm_f = []
        n_kept = 0
        for hh in range(1, 32):
            fhh = hh * f0_est
            if fhh > self.F_HIGH or len(harm_f) >= 14:
                break
            bb = int(round(fhh / self.df))
            if bb < 1 or bb > self.nb - 2:
                continue
            bb = bb - 1 + int(np.argmax(whitened[bb - 1:bb + 2]))
            if whitened[bb] >= 1.65:
                if hh <= 8:
                    n_kept += 1
                if 300.0 <= self.f[bb] <= self.F_HIGH:
                    harm_f.append(float(self.f[bb]))
        comb_score = smax / (smax + 0.85)
        detected = (n_kept >= 3 and comb_score >= 0.40 and (not transient) and (not learning))
        if not detected and not learning:
            harm_f = []

        # 3. Rank-3 SVD spatial noise subspace update (all 3 plates while learning, 1 plate/hop afterwards)
        tracking = (2 <= self.status <= 4)
        az_r, el_r = math.radians(self.last_az), math.radians(self.last_el)
        vt = np.array([math.cos(el_r) * math.cos(az_r), math.cos(el_r) * math.sin(az_r), math.sin(el_r)])
        if tracking and float(vt @ self.last_v) > self.cos3:
            self.still_s += self.Ts
        else:
            self.still_s = 0.0
            self.last_v = vt
        if tracking:
            if harm_f:
                self.lastH = list(harm_f)
            self.lost_s = 0.0
        else:
            self.lost_s += self.Ts
        protect = (tracking and self.still_s < self.PROTECT_MAX_S) or ((not tracking) and self.lost_s <= self.HOLD_S and len(self.lastH) > 0)

        if (not transient) and (learning or self.nlearn_b >= 4):
            frozen = np.zeros(self.nband, dtype=bool)
            if protect and not learning:
                for fh_l in self.lastH:
                    jb = int((int(round(fh_l / self.df)) - self.b0) // self.BW)
                    frozen[max(jb - 1, 0):min(jb + 2, self.nband)] = True
            plates = (0, 1, 2) if learning else (self.step_n % 3,)
            ff = 1.0 if learning else math.exp(-3.0 * self.Ts / (2.0 * self.TAU_S))
            upd = np.flatnonzero(~frozen)
            if upd.size > 0:
                for p in plates:
                    Xp = F_plates[p][self.b0:self.b1].T  # (128, nband*BW)
                    Xb = Xp.reshape(128, self.nband, self.BW).transpose(1, 0, 2)[upd]  # (n_upd, 128, BW)
                    if self.nlearn_b == 0:
                        M = Xb
                    else:
                        Vs = self.V[p, upd] * (ff * self.S[p, upd])[:, None, :]
                        M = np.concatenate([Vs, Xb], axis=2)
                    U_svd, sv, _ = np.linalg.svd(M, full_matrices=False)
                    self.V[p, upd] = U_svd[:, :, :self.K].astype(np.complex64)
                    self.S[p, upd] = sv[:, :self.K].astype(np.float32)
            if learning:
                self.nlearn_b += 1

        if learning:
            self.reset_track()
            self.status = 5
            return dict(
                nf_status="LEARNING",
                nf_tracked=False,
                nf_site_learned=self.nlearn_b >= 4,
                nf_learn_frames=int(self.nlearn_b),
                nf_tone_hz=round(f0_est, 1),
                nf_novelty=0.0,
                nf_confidence=0.0,
            )

        # 4. Delay-and-sum beamforming on SVD-cleaned harmonic bins
        cancel = self.nlearn_b >= 4
        plate_maps = np.zeros((self.nE, self.nA, 3), dtype=np.float64)
        G = self.nA * self.nE
        for p in range(3):
            Sm = np.zeros(G, dtype=np.float64)
            L = 0
            TAU_p = self.TAU[p]
            Fp = F_plates[p]
            for fh_l in harm_f:
                b = int(round(fh_l / self.df))
                x = Fp[b].astype(np.complex64)
                if cancel and self.b0 <= b < self.b1:
                    Q = self.V[p, (b - self.b0) // self.BW]
                    x = x - Q @ (Q.conj().T @ x)
                en = float((x.real * x.real + x.imag * x.imag).sum())
                if en <= 0.0:
                    continue
                ang = np.float32(-2.0 * np.pi * (b * self.df)) * TAU_p
                ca, sa = np.cos(ang), np.sin(ang)
                re = ca @ x.real - sa @ x.imag
                im = ca @ x.imag + sa @ x.real
                Sm += (re.astype(np.float64) ** 2 + im.astype(np.float64) ** 2) / (128.0 * en)
                L += 1
            if L > 0:
                plate_maps[:, :, p] = (Sm / L).reshape(self.nA, self.nE).T
        pm = plate_maps.mean(axis=2)

        # 5. 2-second memory map + 4-state Kalman tracker
        tone = detected and len(harm_f) >= 2
        a_sm = math.exp(-self.Ts / 2.0)
        self.ACC = a_sm * self.ACC + (1.0 - a_sm) * pm if tone else a_sm * self.ACC
        k = int(np.argmax(self.ACC.ravel(order="F")))
        pk = float(self.ACC.ravel(order="F")[k])
        ie, ia = k % self.nE, k // self.nE
        az, el = float(self.AZ[ia]), float(self.EL[ie])
        if pk > 0.0:
            stp = float(self.AZ[1] - self.AZ[0])
            aa = self.ACC[ie, (ia - 1) % self.nA]
            bb = self.ACC[ie, (ia + 1) % self.nA]
            den = 2.0 * (2.0 * pk - aa - bb)
            if den > 1e-12:
                az = (az + stp * min(max((bb - aa) / den, -0.5), 0.5)) % 360.0
            if 0 < ie < self.nE - 1:
                estp = float(self.EL[1] - self.EL[0])
                aa = self.ACC[ie - 1, ia]
                bb = self.ACC[ie + 1, ia]
                den = 2.0 * (2.0 * pk - aa - bb)
                if den > 1e-12:
                    el = el + estp * min(max((bb - aa) / den, -0.5), 0.5)

        v_dir = np.array([
            math.cos(math.radians(el)) * math.cos(math.radians(az)),
            math.cos(math.radians(el)) * math.sin(math.radians(az)),
            math.sin(math.radians(el)),
        ])
        el_g = np.deg2rad(self.EL)[:, None]
        az_g = np.deg2rad(self.AZ)[None, :]
        dotp = (np.sin(el_g) * math.sin(math.radians(self.EL[ie]))
                + np.cos(el_g) * math.cos(math.radians(self.EL[ie])) * np.cos(az_g - math.radians(self.AZ[ia])))
        far = dotp < self.cos35
        other = max(0.0, float(self.ACC[far].max())) if far.any() else 0.0
        contrast = pk / max(other, 1e-12)

        hit = False
        if tone and pk * 128.0 >= 4.5:
            kf = int(np.argmax(pm.ravel(order="F")))
            fe, fa = kf % self.nE, kf // self.nE
            vf = np.array([
                math.cos(math.radians(self.EL[fe])) * math.cos(math.radians(self.AZ[fa])),
                math.cos(math.radians(self.EL[fe])) * math.sin(math.radians(self.AZ[fa])),
                math.sin(math.radians(self.EL[fe])),
            ])
            agree = sum(
                1 for p in range(3)
                if plate_maps[ie, ia, p] * 128.0 >= 4.5 and plate_maps[ie, ia, p] >= 0.5 * plate_maps[:, :, p].max()
            )
            hit = (float(vf @ v_dir) >= self.cos20) and (agree >= 2) and (contrast >= 1.05)

        warm_need = getattr(self, "base_warm_target", self.BASE_WARM)
        novelty = pk / max(float(self.BASE[ie, ia]), 1e-12)
        if not self.confirmed:
            self.nbase += 1
            if tone:
                self.ntone += 1
                if self.nbase <= warm_need:
                    self.BASE = self.BASE + (pm - self.BASE) / float(self.ntone)
                else:
                    self.BASE = self.BASE + (pm - self.BASE) * (1.0 - math.exp(-self.Ts / self.BASE_TAU))
            elif self.nbase <= warm_need and self.ntone == 0:
                self.BASE = np.maximum(self.BASE, pm)
        if self.save_after_learn and (not self.confirmed) and self.nbase >= warm_need:
            self.save_site()
            self.save_after_learn = False

        self.hist = np.append(self.hist[1:], 1.0 if hit else 0.0)
        n5 = float(self.hist[3:8].sum())

        Ts = self.Ts
        Fm = np.array([[1, Ts, 0, 0], [0, 1, 0, 0], [0, 0, 1, Ts], [0, 0, 0, 1]], dtype=np.float64)
        q1 = np.array([[Ts ** 4 / 4.0, Ts ** 3 / 2.0], [Ts ** 3 / 2.0, Ts ** 2]], dtype=np.float64) * (self.QACC ** 2)
        Q_kf = np.block([[q1, np.zeros((2, 2))], [np.zeros((2, 2)), q1]])
        H_kf = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
        R_kf = np.eye(2, dtype=np.float64) * (self.RMEAS ** 2)

        x, Pk = self.x, self.Pk
        if self.confirmed:
            x = Fm @ x
            Pk = Fm @ Pk @ Fm.T + Q_kf
            innov = np.array([(az - x[0] + 180.0) % 360.0 - 180.0, el - x[2]], dtype=np.float64)
            if hit and abs(innov[0]) <= self.GATE_AZ and abs(innov[1]) <= self.GATE_EL:
                Sk = H_kf @ Pk @ H_kf.T + R_kf
                Kk = Pk @ H_kf.T @ np.linalg.inv(Sk)
                x = x + Kk @ innov
                Pk = (np.eye(4) - Kk @ H_kf) @ Pk
                self.coast = 0.0
                self.status = 3
            elif n5 >= 3.0 and abs(innov[0]) > self.GATE_AZ:
                x = np.array([az, 0.0, el, 0.0], dtype=np.float64)
                Pk = np.diag([9.0, 25.0, 9.0, 25.0])
                self.coast = 0.0
                self.status = 3
            else:
                self.coast += Ts
                x[1] *= 0.9
                x[3] *= 0.9
                if self.coast <= self.COAST_MAX_S:
                    self.status = 4
                else:
                    self.confirmed = False
                    self.status = int(tone)
            x[0] = x[0] % 360.0
            x[2] = min(max(x[2], -15.0), 85.0)
        else:
            if n5 >= 3.0 and novelty >= self.NOV_MIN and self.nbase > warm_need:
                self.confirmed = True
                x = np.array([az, 0.0, el, 0.0], dtype=np.float64)
                Pk = np.diag([9.0, 25.0, 9.0, 25.0])
                self.coast = 0.0
                self.status = 3
            elif n5 >= 1.0 and hit:
                self.status = 2
            else:
                self.status = int(tone)

        self.x, self.Pk = x, Pk
        if self.confirmed:
            self.last_az = float(x[0]) % 360.0
            self.last_el = float(x[2])

        tracked = self.status in (3, 4)
        out = dict(
            nf_status=STATUS_NAMES.get(self.status, "NO_TONE"),
            nf_tracked=bool(tracked),
            nf_site_learned=bool(self.nlearn_b >= 4),
            nf_learn_frames=int(self.nlearn_b),
            nf_tone_hz=round(f0_est, 1) if tone else None,
            nf_novelty=round(min(novelty, 999.0), 2),
            nf_confidence=round(float(self.hist.sum() / 8.0), 2),
        )
        if tracked:
            out.update(
                nf_azimuth_deg=round(self.last_az, 1) % 360.0,
                nf_elevation_deg=round(self.last_el, 1),
            )
        return out
