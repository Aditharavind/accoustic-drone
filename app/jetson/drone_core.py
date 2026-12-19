"""
Drone detector core (no GUI):  data catalog, recording reader, plate geometry, beamformer,
harmonic drone detector, synthetic long-range drone generator, tracker.

World frame used everywhere:  E (x, east), N (y, north), U (z, up), metres, origin = foot of the mast.
Azimuth = compass bearing (0 = north, 90 = east), elevation above horizontal (deg).
"""
import os, re, sys, json, glob, csv, math, time
import numpy as np

HERE = (os.path.dirname(sys.executable) if getattr(sys, 'frozen', False)      # exe: files next to the exe
        else os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = HERE                     # self-contained folder
sys.path.insert(0, RAW_DIR)
from array_stream import (REC_DTYPE, HDR_LEN, N_MICS, FS, packet_seq, clean_order,   # noqa: E402
                          packets_to_samples)

CALIB_PATH = os.path.join(HERE, 'calibration.json')
GEOM_PATH = os.path.join(RAW_DIR, 'mic_geometry_LS8026F.csv')
PLATES = ['C9', 'B2', 'A8']

DEFAULT_CALIB = {
    "speed_of_sound": 349.0,
    "temp_c": 30.0, "humidity_pct": 60.0,
    "geometry_scale": 2.863,
    "plates": {
        "C9": {"ip": "192.168.0.9", "frame_xyz_mm": [-520.0, 0.0, 1300.0], "facing_deg": 0.0,
               "rot90": 0, "mirror": False, "yaw_offset_deg": 0.0},
        "B2": {"ip": "192.168.0.2", "frame_xyz_mm": [260.0, 450.33, 1300.0], "facing_deg": 120.0,
               "rot90": 0, "mirror": False, "yaw_offset_deg": 0.0},
        "A8": {"ip": "192.168.0.8", "frame_xyz_mm": [260.0, -450.33, 1300.0], "facing_deg": 240.0,
               "rot90": 0, "mirror": False, "yaw_offset_deg": 0.0},
    },
    "signature": None,
}


def load_calib(path=CALIB_PATH):
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            c = json.load(f)
        for k, v in DEFAULT_CALIB.items():
            c.setdefault(k, v)
        return c
    return json.loads(json.dumps(DEFAULT_CALIB))


def save_calib(c, path=CALIB_PATH):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(c, f, indent=2)


# =====================================================================  geometry
def vendor_layout():
    with open(GEOM_PATH, encoding='utf-8') as f:
        rows = list(csv.DictReader(l for l in f if not l.startswith('#')))
    return np.array([[float(r['ls9216_x_mm']), float(r['ls9216_y_mm'])] for r in rows]) / 1000.0


def frame_to_world(xyz_mm):
    """Collector convention: frame -X points to true north (C9 at frame (-520,0) faces north)."""
    x, y, z = np.asarray(xyz_mm, float) / 1000.0
    return np.array([-y, -x, z])


def plate_axes(facing_deg):
    """Unit vectors (normal = outward, right = to the right of an observer standing behind the plate
    looking outward, up)."""
    a = math.radians(facing_deg)
    n = np.array([math.sin(a), math.cos(a), 0.0])
    r = np.array([math.cos(a), -math.sin(a), 0.0])
    return n, r, np.array([0.0, 0.0, 1.0])


def local_layout(scale, rot90=0, mirror=False):
    V = vendor_layout() * scale
    if mirror:
        V = V * np.array([-1.0, 1.0])
    k = int(rot90) % 4
    c, s = [1, 0, -1, 0][k], [0, 1, 0, -1][k]
    return V @ np.array([[c, s], [-s, c]])


def mic_positions(calib, name):
    """(128, 3) world positions of one plate's mics."""
    p = calib['plates'][name]
    cen = frame_to_world(p['frame_xyz_mm'])
    n, r, u = plate_axes(p['facing_deg'] + p.get('yaw_offset_deg', 0.0))
    L = local_layout(calib['geometry_scale'], p.get('rot90', 0), p.get('mirror', False))
    return cen[None] + L[:, :1] * r[None] + L[:, 1:] * u[None]


def plate_center(calib, name):
    return frame_to_world(calib['plates'][name]['frame_xyz_mm'])


def unit_vec(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.stack([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)], -1)


def wrap180(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


# =====================================================================  atmosphere
def air_absorption_db_per_m(f, temp_c=20.0, rh=60.0, pa_kpa=101.325):
    """ISO 9613-1 pure-tone atmospheric absorption (dB/m)."""
    f = np.asarray(f, float)
    T, T0, T01 = temp_c + 273.15, 293.15, 273.16
    pr = pa_kpa / 101.325
    psat = 10 ** (-6.8346 * (T01 / T) ** 1.261 + 4.6151)
    h = rh * psat / pr
    frO = pr * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    frN = pr * (T / T0) ** -0.5 * (9 + 280 * h * np.exp(-4.170 * ((T / T0) ** (-1 / 3) - 1)))
    return 8.686 * f ** 2 * (1.84e-11 / pr * (T / T0) ** 0.5 + (T / T0) ** -2.5 * (
        0.01275 * np.exp(-2239.1 / T) / (frO + f ** 2 / frO) +
        0.1068 * np.exp(-3352.0 / T) / (frN + f ** 2 / frN)))


# =====================================================================  data catalog
FOLDER_RE = re.compile(r'(\d+)_brg([\d.]+)_d([\d.]+)m')


def scan_sessions(roots):
    """Find every recording folder (drone/ and background/) below the given roots.
    New sessions / recordings are picked up automatically - just add folders and re-scan."""
    out = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for typ in ('drone', 'background'):
            pattern_list = [os.path.join(root, typ, '*'), os.path.join(root, '*', typ, '*')]
            for pat in pattern_list:
                for d in sorted(glob.glob(pat)):
                    pk = {n: os.path.join(d, n + '.pkt') for n in PLATES
                          if os.path.exists(os.path.join(d, n + '.pkt'))
                          and os.path.getsize(os.path.join(d, n + '.pkt')) >= 100 * REC_DTYPE.itemsize}   # skip empty files
                    if not pk:
                        continue
                    meta = {}
                    mp = os.path.join(d, 'meta.json')
                    if os.path.exists(mp):
                        try:
                            with open(mp, encoding='utf-8') as f:
                                meta = json.load(f)
                        except Exception:
                            meta = {}
                    m = FOLDER_RE.search(os.path.basename(d))
                    brg = meta.get('bearing_deg', float(m.group(2)) if m else None)
                    dist = meta.get('distance_m', float(m.group(3)) if m else None)
                    session = os.path.basename(os.path.dirname(os.path.dirname(d)))
                    out.append(dict(path=d, name=os.path.basename(d), session=session, type=typ,
                                    bearing_deg=None if brg in (None, '') else float(brg),
                                    distance_m=None if dist in (None, '') else float(dist),
                                    height_m=float(meta.get('height_m', 0.85) or 0.85),
                                    quality=meta.get('quality', 'OK'), drone_model=meta.get('drone_model', ''),
                                    drone_state=meta.get('drone_state', ''),
                                    temp_c=meta.get('temp_c'), humidity_pct=meta.get('humidity_pct'),
                                    linked=meta.get('linked_rec_id'), rec_id=meta.get('rec_id'),
                                    files=pk, has_meta=bool(meta), sim=int(meta.get('sim', 0) or 0)))
    seen, uniq = set(), []
    for r in out:
        if r['path'] not in seen:
            seen.add(r['path'])
            uniq.append(r)
    return uniq


def drone_position(rec):
    """World position (E, N, U) of the drone of a recording (from bearing / distance / height)."""
    b, d = math.radians(rec['bearing_deg']), rec['distance_m']
    return np.array([d * math.sin(b), d * math.cos(b), rec.get('height_m', 0.85)])


# =====================================================================  recording reader
class PktFile:
    """Random access to one .pkt file (memory mapped, stale packets removed, gaps zero-filled on read)."""

    def __init__(self, path):
        self.mm = np.memmap(path, dtype=REC_DTYPE, mode='r')
        seq = packet_seq(np.asarray(self.mm['pkt'][:, :HDR_LEN]))
        keep, self.missing, self.dropped = clean_order(seq)
        self.keep = keep
        self.seq = seq[keep] - (seq[keep][0] if len(keep) else 0)
        self.n_samples = int(self.seq[-1] + 1) * 4 if len(keep) else 0
        # position of each sequence number in keep (or -1 if missing)
        self.lut = np.full(int(self.seq[-1] + 1) if len(keep) else 0, -1, np.int64)
        self.lut[self.seq] = keep

    def read(self, s0, n):
        """Samples [s0, s0+n) as float32 (n, 128); missing packets are zeros."""
        p0, p1 = s0 // 4, (s0 + n + 3) // 4
        p1 = min(p1, len(self.lut))
        out = np.zeros(((p1 - p0) * 4, N_MICS), np.float32)
        if p1 > p0:
            idx = self.lut[p0:p1]
            ok = idx >= 0
            if ok.any():
                raw = np.asarray(self.mm['pkt'][idx[ok]])
                x = packets_to_samples(raw).reshape(-1, 4, N_MICS)
                out.reshape(-1, 4, N_MICS)[ok] = x
        o = s0 - p0 * 4
        res = out[o:o + n]
        if len(res) < n:
            res = np.concatenate([res, np.zeros((n - len(res), N_MICS), np.float32)])
        return res


class Recording:
    """All plates of one recording folder, aligned at their first packet."""

    def __init__(self, rec):
        self.rec = rec
        self.files = {n: PktFile(p) for n, p in rec['files'].items()}
        self.n_samples = min(f.n_samples for f in self.files.values())

    @property
    def duration(self):
        return self.n_samples / FS

    def read(self, s0, n):
        return {k: f.read(s0, n) for k, f in self.files.items()}


# =====================================================================  beamformer
class Beamformer:
    """Frequency-domain delay-and-sum beamformer for one plate.
    process(x) -> P (n_bins, n_dirs): beam power spectrum for every look direction."""

    def __init__(self, mic_pos, dirs_uv, c=349.0, nfft=4096, fmin=300.0, fmax=3200.0, chunk=32):
        self.pos = np.asarray(mic_pos, float)
        self.uv = np.asarray(dirs_uv, float)                       # (D, 3) unit vectors towards source
        self.c, self.nfft = c, nfft
        self.f = np.fft.rfftfreq(nfft, 1.0 / FS)
        self.bins = np.where((self.f >= fmin) & (self.f <= fmax))[0]
        self.fb = self.f[self.bins]
        self.win = np.hanning(nfft).astype(np.float32)
        ref = self.pos.mean(0)
        tau = (self.uv @ (self.pos - ref).T) / c                    # (D, M) advance of each mic
        df = FS / nfft
        self.chunk = chunk
        self.step = np.exp(2j * np.pi * df * tau)                   # one-bin phase step
        self.pow_tab = np.exp(2j * np.pi * df * np.arange(chunk)[:, None, None] * tau[None]).astype(np.complex64)
        self.start = np.exp(2j * np.pi * self.fb[0] * tau)
        self.chunk_step = np.exp(2j * np.pi * df * chunk * tau)
        self.tau = tau

    def snapshots(self, x, hop=None):
        hop = hop or self.nfft // 2
        x = x - x.mean(0)
        n = (len(x) - self.nfft) // hop + 1
        fr = np.stack([np.fft.rfft(x[i * hop:i * hop + self.nfft] * self.win[:, None], axis=0)[self.bins]
                       for i in range(max(n, 0))])                  # (T, F, M)
        return fr.astype(np.complex64)

    def process(self, x, hop=None):
        X = self.snapshots(x, hop)                                   # (T, F, M)
        T, F, M = X.shape
        Xt = np.ascontiguousarray(X.transpose(1, 2, 0))              # (F, M, T)
        P = np.empty((F, len(self.uv)), np.float32)
        cur = self.start.copy()
        for k0 in range(0, F, self.chunk):
            k1 = min(F, k0 + self.chunk)
            A = (cur.astype(np.complex64)[None] * self.pow_tab[:k1 - k0]).conj()   # (c, D, M)
            B = np.matmul(A, Xt[k0:k1])                              # (c, D, T)
            P[k0:k1] = (B.real ** 2 + B.imag ** 2).mean(2) / (M * M)
            cur = cur * self.chunk_step
            cur /= np.abs(cur)
        return P

    def steer_signal(self, x, u):
        """Delay-and-sum time signal towards unit vector u (whole band)."""
        ref = self.pos.mean(0)
        tau = (self.pos - ref) @ u / self.c
        X = np.fft.rfft(x - x.mean(0), axis=0)
        f = np.fft.rfftfreq(len(x), 1.0 / FS)
        Y = (X * np.exp(-2j * np.pi * f[:, None] * tau[None])).mean(1)
        return np.fft.irfft(Y, len(x))


def direction_grid(az_step=3.0, el_min=-6.0, el_max=60.0, el_step=3.0):
    az = np.arange(0, 360, az_step)
    el = np.arange(el_min, el_max + 1e-6, el_step)
    A, E = np.meshgrid(az, el)
    return A.ravel(), E.ravel(), (len(el), len(az))


# =====================================================================  harmonic detector
class HarmonicDetector:
    """Looks for a drone-like harmonic comb (blade-pass frequency f0 and its multiples) in each beam.
    Works for any multirotor (the comb, not the exact Phantom spectrum, is detected)."""

    def __init__(self, fb, f0_min=80.0, f0_max=420.0, n_harm=14, smooth_hz=70.0):
        self.fb = fb
        df = fb[1] - fb[0]
        self.df = df
        self.half = max(3, int(round(smooth_hz / df)))
        self.f0 = np.arange(f0_min, f0_max, df / 2)
        idx, msk = [], []
        for f0 in self.f0:
            h = f0 * np.arange(1, n_harm + 1)
            k = np.round((h - fb[0]) / df).astype(int)
            ok = (k >= 1) & (k < len(fb) - 1)
            kk = np.zeros(n_harm, int)
            kk[ok] = k[ok]
            idx.append(kk)
            msk.append(ok)
        self.idx = np.array(idx)
        self.msk = np.array(msk, np.float32)
        self.nh = self.msk.sum(1)

    fast_floor = False

    def _run_mean(self, L):
        h = self.half
        c = np.cumsum(np.pad(L, ((h + 1, h), (0, 0)), mode='edge'), 0)
        return (c[2 * h + 1:] - c[:-2 * h - 1]) / (2 * h + 1)

    def tonal_excess(self, P):
        """dB above the local spectral floor (running median over +-smooth_hz;
        fast_floor: two-pass running mean that ignores tonal peaks - ~10x faster)."""
        L = 10 * np.log10(P + 1e-12)
        if self.fast_floor:
            f1 = self._run_mean(L)
            return L - self._run_mean(np.minimum(L, f1 + 1.0))
        F = len(L)
        step = max(1, self.half // 4)                                # median on a decimated grid ...
        cen = np.arange(0, F, step)
        floor_c = np.stack([np.median(L[max(0, c - self.half):c + self.half + 1], 0) for c in cen])
        i = np.arange(F)                                             # ... then linear interpolation
        j = np.clip(np.searchsorted(cen, i) - 1, 0, len(cen) - 2) if len(cen) > 1 else np.zeros(F, int)
        if len(cen) > 1:
            w = ((i - cen[j]) / (cen[j + 1] - cen[j]))[:, None]
            floor = floor_c[j] * (1 - w) + floor_c[j + 1] * w
        else:
            floor = np.repeat(floor_c, F, 0)
        return L - floor

    def score(self, P):
        """P: (F, D) beam power.  Returns comb score (D,), best f0 (D,), tonal excess (F, D)."""
        E = self.tonal_excess(P)
        Em = np.maximum(E, np.roll(E, 1, 0))                         # tolerate +-1 bin drift
        Em = np.maximum(Em, np.roll(E, -1, 0))
        Ec = np.clip(Em, 0, 15)
        S = (Ec[self.idx] * self.msk[:, :, None]).sum(1) / self.nh[:, None]    # (n_f0, D)
        # penalise sub-harmonics: f0/2 would also hit all harmonics of f0 at even indices
        best = np.argmax(S, 0)
        return S[best, np.arange(S.shape[1])], self.f0[best], E


# =====================================================================  synthetic drones
def propagate(source, r_from, r_to, temp_c, rh, fs=FS):
    """Move a recorded source signal from range r_from to range r_to:
    spherical spreading (r_from/r_to) + ISO 9613-1 air absorption over (r_to - r_from)."""
    X = np.fft.rfft(source)
    f = np.fft.rfftfreq(len(source), 1.0 / fs)
    a = air_absorption_db_per_m(np.maximum(f, 1.0), temp_c, rh) * (r_to - r_from)
    g = (r_from / r_to) * 10 ** (-a / 20.0)
    return np.fft.irfft(X * g, len(source))


def place_on_plates(sig, u, mic_pos_by_plate, calib, rear_gain=0.3, fs=FS):
    """Plane wave from unit vector u -> per-plate (n,128) signals with the right inter-mic delays.
    Includes the delay between plates (all relative to the mast origin)."""
    out = {}
    n = len(sig)
    nfft = 1 << int(math.ceil(math.log2(n + 256)))
    S = np.fft.rfft(sig, nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    c = calib['speed_of_sound']
    for name, pos in mic_pos_by_plate.items():
        tau = -(pos @ u) / c                                          # arrival delay vs origin
        face = calib['plates'][name]['facing_deg']
        nrm = plate_axes(face)[0]
        g = 1.0 if nrm @ u > 0 else rear_gain                         # plate body shadows rear sound
        Y = S[:, None] * np.exp(-2j * np.pi * f[:, None] * tau[None]) * g
        out[name] = np.fft.irfft(Y, nfft, axis=0)[:n].astype(np.float32)
    return out


class SyntheticDrone:
    """A drone source built from a real close-range recording, played at any range / direction.
    pitch: 1.0 = Phantom as recorded; <1 bigger/slower rotors, >1 smaller/faster drone.
    level_db: extra loudness (+ = louder drone than the Phantom)."""

    def __init__(self, src_sig, src_range, az, el, rng, speed=0.0, heading=0.0, climb=0.0,
                 pitch=1.0, level_db=0.0, label='drone', offset=0):
        if pitch != 1.0:
            n = int(len(src_sig) / pitch)
            src_sig = np.interp(np.arange(n) * pitch, np.arange(len(src_sig)), src_sig)
        self.src = src_sig.astype(np.float64) * 10 ** (level_db / 20.0)
        self.src_range = src_range
        u = unit_vec(az, el)
        self.p0 = u * rng
        v = np.array([math.sin(math.radians(heading)), math.cos(math.radians(heading)), 0.0]) * speed
        v[2] = climb
        self.v = v
        self.pitch, self.level_db, self.label, self.offset = pitch, level_db, label, offset

    def position(self, t):
        return self.p0 + self.v * t

    def az_el_range(self, t):
        p = self.position(t)
        r = float(np.linalg.norm(p))
        return math.degrees(math.atan2(p[0], p[1])) % 360, math.degrees(math.asin(p[2] / r)), r

    def chunk(self, s0, n):
        L = len(self.src)
        idx = (np.arange(s0, s0 + n) + self.offset) % L
        return self.src[idx]


class SyntheticScene:
    """Real multichannel background + any number of synthetic drones -> per-plate (n,128) blocks."""

    def __init__(self, calib, background: Recording, drones, temp_c=None, rh=None, block=8000):
        self.calib = calib
        self.bg = background
        self.drones = list(drones)
        self.temp = calib['temp_c'] if temp_c is None else temp_c
        self.rh = calib['humidity_pct'] if rh is None else rh
        self.mics = {n: mic_positions(calib, n) for n in background.files}
        self.block = block
        self.win = np.hanning(2 * block + 1)[:-1]                    # 50 % overlap-add, sums to 1
        self.tail = {n: np.zeros((block, N_MICS), np.float32) for n in self.mics}
        self.s = 0

    def _drone_block(self, d, s0, n):
        t = (s0 + n / 2) / FS
        az, el, r = d.az_el_range(t)
        sig = propagate(d.chunk(s0, n), d.src_range, r, self.temp, self.rh)
        return place_on_plates(sig, unit_vec(az, el), self.mics, self.calib)

    def read(self, n):
        """Next n samples (n must be a multiple of block)."""
        out = {k: np.zeros((n, N_MICS), np.float32) for k in self.mics}
        B = self.block
        for j in range(0, n, B):
            s0 = self.s + j
            acc = {k: np.zeros((2 * B, N_MICS), np.float32) for k in self.mics}
            for d in self.drones:
                blk = self._drone_block(d, s0, 2 * B)
                for k in acc:
                    acc[k] += blk[k] * self.win[:, None].astype(np.float32)
            for k in out:
                out[k][j:j + B] = self.tail[k] + acc[k][:B]
                self.tail[k] = acc[k][B:]
        bgs = (self.s % max(1, self.bg.n_samples - n))
        bg = self.bg.read(bgs, n)
        for k in out:
            out[k] += bg[k]
        self.s += n
        return out

    def truth(self):
        t = self.s / FS
        return [dict(label=d.label, az=a, el=e, range=r) for d in self.drones for a, e, r in [d.az_el_range(t)]]


# =====================================================================  tracker
class Track:
    _next = 1

    def __init__(self, det, t):
        self.id = Track._next
        Track._next += 1
        self.az, self.el = det['az'], det['el']
        self.vaz = self.vel = 0.0
        self.hits, self.miss, self.age = 1, 0, 1
        self.score = det['score']
        self.hist = [(t, self.az, self.el)]
        self.t = t
        self.f0 = det.get('f0', 0)
        self.level = det.get('level_db', 0)
        self.confirmed = False

    def predict(self, t):
        dt = t - self.t
        return (self.az + self.vaz * dt) % 360, self.el + self.vel * dt


class Tracker:
    """Alpha-beta tracker on (azimuth, elevation). Confirm after 3 hits, drop after 6 misses."""

    def __init__(self, gate_deg=12.0, alpha=0.5, beta=0.2, confirm=3, max_miss=6):
        self.tracks, self.gate, self.a, self.b = [], gate_deg, alpha, beta
        self.confirm, self.max_miss = confirm, max_miss

    def update(self, dets, t):
        used = set()
        for tr in sorted(self.tracks, key=lambda x: -x.hits):
            paz, pel = tr.predict(t)
            best, bd = None, self.gate
            for i, d in enumerate(dets):
                if i in used:
                    continue
                dd = math.hypot(wrap180(d['az'] - paz) * math.cos(math.radians(pel)), d['el'] - pel)
                if dd < bd:
                    best, bd = i, dd
            dt = max(t - tr.t, 1e-3)
            if best is not None:
                d = dets[best]
                used.add(best)
                raz, rel = wrap180(d['az'] - paz), d['el'] - pel
                tr.az = (paz + self.a * raz) % 360
                tr.el = pel + self.a * rel
                tr.vaz += self.b * raz / dt
                tr.vel += self.b * rel / dt
                f_ok = (not tr.f0) or any(abs(d.get('f0', 0) / tr.f0 / q - 1) < 0.05 for q in (1.0, 2.0, 0.5))
                tr.hits = tr.hits + 1 if f_ok else max(1, tr.hits - 1)   # gliding pitch (speech) never confirms
                tr.miss = 0
                tr.score = 0.6 * tr.score + 0.4 * d['score']
                tr.f0, tr.level = d.get('f0', 0), d.get('level_db', 0)
            else:
                tr.az, tr.el = paz, pel
                tr.miss += 1
                tr.score *= 0.8
            tr.t = t
            tr.age += 1
            tr.hist.append((t, tr.az, tr.el))
            del tr.hist[:-120]
            if tr.hits >= self.confirm:
                tr.confirmed = True
        for i, d in enumerate(dets):
            if i not in used:
                self.tracks.append(Track(d, t))
        self.tracks = [tr for tr in self.tracks if tr.miss <= (self.max_miss if tr.confirmed else 1)]
        keep = []                                     # merge tracks sitting on the same spot (keep the older)
        for tr in sorted(self.tracks, key=lambda x: (-x.hits, x.id)):
            if all(math.hypot(wrap180(tr.az - k.az) * math.cos(math.radians(tr.el)), tr.el - k.el) > self.gate / 2
                   for k in keep):
                keep.append(tr)
        self.tracks = keep
        return self.tracks


# =====================================================================  drone source signal
SRC_CACHE = os.path.join(HERE, 'cache')


def drone_source_signal(calib, rec, sec=30.0):
    """Mono drone signal from a close-range recording: delay-and-sum beam of the best-facing plate
    towards the known drone position (cached in ./cache). Returns (signal, range_from_that_plate_m)."""
    os.makedirs(SRC_CACHE, exist_ok=True)
    key = os.path.join(SRC_CACHE, rec['session'] + '_' + rec['name'] + '.npz')
    if os.path.exists(key):
        m = np.load(key)
        return m['sig'], float(m['range'])
    pos = drone_position(rec)
    best, bn = -2.0, None
    for n in rec['files']:
        cen = plate_center(calib, n)
        u = (pos - cen) / np.linalg.norm(pos - cen)
        cth = plate_axes(calib['plates'][n]['facing_deg'])[0] @ u
        if cth > best:
            best, bn = cth, n
    cen = plate_center(calib, bn)
    u = (pos - cen) / np.linalg.norm(pos - cen)
    f = PktFile(rec['files'][bn])
    x = f.read(0, min(f.n_samples, int(sec * FS)))
    bf = Beamformer(mic_positions(calib, bn), u[None], calib['speed_of_sound'])
    sig = bf.steer_signal(x, u).astype(np.float32)
    rng = float(np.linalg.norm(pos - cen))
    np.savez(key, sig=sig, range=rng, plate=bn)
    return sig, rng
