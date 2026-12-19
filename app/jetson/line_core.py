"""
Flexible layout: ANY number of arrays (2, 3, 4 ...), each placed anywhere on the ground, all plates facing
the same way ("front"). Arrays can be switched off (e.g. B2 lent out) without deleting them.

Coordinate system (metres), shown everywhere in the app:
    origin = a ground point you choose (normally directly below the centre array, e.g. C9)
    X = to the right                     Y = forward (the direction the arrays face)
    Z = height above the ground
Every array has its own X (sideways), Y (ahead) and height.
Directions: bearing = degrees right of the front direction (negative = left), elevation = degrees above horizontal.
The compass bearing of the front direction ('facing_deg') only converts bearings to true north for display.
"""
import os, json, math, itertools
import numpy as np

import sys
HERE = (os.path.dirname(sys.executable) if getattr(sys, 'frozen', False)      # exe: files next to the exe
        else os.path.dirname(os.path.abspath(__file__)))
LAYOUT_PATH = os.path.join(HERE, 'layout.json')
NAMES = []                          # ACTIVE arrays, left to right (filled by set_active / load_layout)

DEFAULT_LAYOUT = {
    "facing_deg": 0.0,              # compass bearing of the front direction (where the arrays look)
    "arrays": {
        "A8": {"ip": "192.168.0.8", "x_m": -4.0, "forward_m": 0.0, "height_m": 1.2, "tilt_deg": 0.0,
               "yaw_trim_deg": 0.0, "enabled": True},
        "C9": {"ip": "192.168.0.9", "x_m": 0.0, "forward_m": 0.0, "height_m": 1.4, "tilt_deg": 0.0,
               "yaw_trim_deg": 0.0, "enabled": True},
        "B2": {"ip": "192.168.0.2", "x_m": 4.0, "forward_m": 0.0, "height_m": 1.2, "tilt_deg": 0.0,
               "yaw_trim_deg": 0.0, "enabled": True},
    },
    "temp_c": 30.0,
    "humidity_pct": 60.0,
}
_OLD_X = {'A8': lambda L: -L.get('dist_AC_m', 4.0), 'C9': lambda L: 0.0, 'B2': lambda L: L.get('dist_CB_m', 4.0)}


def normalize(L):
    """Bring any layout (also the old 'dist_AC_m / dist_CB_m' format stored in old recordings) to the
    flexible format: every array has x_m, forward_m, height_m, tilt_deg, yaw_trim_deg, enabled."""
    L = json.loads(json.dumps(L))
    L.setdefault('facing_deg', 0.0)
    L.setdefault('temp_c', 30.0)
    L.setdefault('humidity_pct', 60.0)
    L.setdefault('mode', 'line')                # 'line' = all plates face front; 'node360' = plates face outward
    for n, a in L.get('arrays', {}).items():
        if 'x_m' not in a:
            a['x_m'] = float(_OLD_X[n](L)) if n in _OLD_X else 0.0
        a.setdefault('forward_m', 0.0)
        a.setdefault('height_m', 1.2)
        a.setdefault('tilt_deg', 0.0)
        a.setdefault('yaw_deg', 0.0)            # installed facing, degrees right of the front direction
        a.setdefault('yaw_trim_deg', 0.0)
        a.setdefault('enabled', True)
        a.setdefault('ip', '')
    L.pop('dist_AC_m', None)
    L.pop('dist_CB_m', None)
    return L


def is_node(L):
    """True for the 360-degree node layout (plates on one mast facing outward, e.g. 0 / 120 / 240 deg)."""
    return L.get('mode', 'line') == 'node360'


NODE_FACING = {'C9': 0.0, 'B2': 120.0, 'A8': 240.0}     # default 360-degree triangle (clockwise, seen from above)


def make_node360(L, radius=0.52, height=None, tilt=10.0, facing=None):
    """Turn the layout into a 360-degree node: every used plate on a circle of 'radius' around the mast
    (origin), facing outward. 3 plates -> 0 / 120 / 240 deg (C9 / B2 / A8 by default)."""
    L = normalize(L)
    L['mode'] = 'node360'
    act = active_names(L)
    facing = dict(facing or {})
    if not facing:
        if set(act) <= set(NODE_FACING) and len(act) == 3:
            facing = {n: NODE_FACING[n] for n in act}
        else:
            facing = {n: 360.0 * i / len(act) for i, n in enumerate(act)}
    for n in act:
        a = L['arrays'][n]
        y = facing[n]
        a['yaw_deg'] = float(y)
        a['x_m'] = round(radius * math.sin(math.radians(y)), 3)
        a['forward_m'] = round(radius * math.cos(math.radians(y)), 3)
        if height is not None:
            a['height_m'] = float(height)
        a['tilt_deg'] = float(tilt)
    return L


def facing_of(L, n):
    """Grid centre of a plate (degrees right of front): its installed yaw in node mode, 0 in line mode."""
    return float(L['arrays'][n].get('yaw_deg', 0.0)) if is_node(L) else 0.0


def active_names(L):
    """Arrays that are switched on, ordered left to right."""
    arr = L['arrays']
    return sorted([n for n, a in arr.items() if a.get('enabled', True)], key=lambda n: arr[n].get('x_m', 0.0))


def set_active(L):
    """Update the module-wide list of active arrays IN PLACE (every module uses lc.NAMES)."""
    NAMES[:] = active_names(L)
    return NAMES


def load_layout(path=LAYOUT_PATH):
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            L = normalize(json.load(f))
        if not L.get('arrays'):
            L = normalize(DEFAULT_LAYOUT)
    else:
        L = normalize(DEFAULT_LAYOUT)
    set_active(L)
    return L


def save_layout(L, path=LAYOUT_PATH):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(L, f, indent=2)
    set_active(L)


def origin(L):
    """Reference point for range / bearing in the display: ground origin raised to the mean array height."""
    hs = [L['arrays'][n]['height_m'] for n in active_names(L)] or [1.0]
    return np.array([0.0, 0.0, float(np.mean(hs))])


def baseline(L):
    """Largest horizontal distance between two active arrays."""
    cs = [center(L, n)[:2] for n in active_names(L)]
    return max([float(np.linalg.norm(a - b)) for a, b in itertools.combinations(cs, 2)] or [0.0])


def speed_of_sound(temp_c):
    return 331.3 * math.sqrt(1 + temp_c / 273.15)


def center(L, n):
    """Plate centre (x, y, z)."""
    a = L['arrays'][n]
    x = a['x_m'] if 'x_m' in a else (_OLD_X[n](L) if n in _OLD_X else 0.0)
    return np.array([x, a.get('forward_m', 0.0), a['height_m']], float)


def plate_axes(L, n):
    """(normal, right, up) of a plate: faces +Y, tilted up by tilt_deg, rotated right by yaw_trim_deg."""
    a = L['arrays'][n]
    t = math.radians(a.get('tilt_deg', 0.0))
    y = math.radians(a.get('yaw_trim_deg', 0.0) + (a.get('yaw_deg', 0.0) if is_node(L) else 0.0))
    nrm = np.array([0.0, math.cos(t), math.sin(t)])
    rgt = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, -math.sin(t), math.cos(t)])
    Rz = np.array([[math.cos(y), math.sin(y), 0], [-math.sin(y), math.cos(y), 0], [0, 0, 1]])   # clockwise yaw
    return Rz @ nrm, Rz @ rgt, Rz @ up


def mic_positions(L, n, local_xy):
    """local_xy: (128, 2) plate layout (x right, y up seen from BEHIND the plate looking out)."""
    c = center(L, n)
    _, r, u = plate_axes(L, n)
    return c[None] + local_xy[:, :1] * r[None] + local_xy[:, 1:] * u[None]


def rel_vec(bearing, elev):
    b, e = np.radians(bearing), np.radians(elev)
    return np.stack([np.sin(b) * np.cos(e), np.cos(b) * np.cos(e), np.sin(e)], -1)


def vec_to_be(u):
    u = np.asarray(u, float)
    return math.degrees(math.atan2(u[0], u[1])), math.degrees(math.asin(np.clip(u[2] / np.linalg.norm(u), -1, 1)))


def ang(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    return math.degrees(math.acos(float(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12), -1, 1))))


def expected_accuracy(L, ranges=(10, 25, 50, 100, 200), sigma_deg=2.5):
    """Approximate horizontal position error straight ahead for each range (baseline = widest array spread)."""
    B = baseline(L)
    s = math.radians(sigma_deg) / math.sqrt(max(1, len(active_names(L)) - 1))   # more arrays share the job
    return [(R, R * R * s / max(B, 0.1), R * s) for R in ranges]   # (range, range-error, lateral-error)


# ============================================================ triangulation
def ls_point(cs, us):
    """Least-squares point closest to all rays (c_i + t u_i)."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for c, u in zip(cs, us):
        u = u / np.linalg.norm(u)
        M = np.eye(3) - np.outer(u, u)
        A += M
        b += M @ c
    p, *_ = np.linalg.lstsq(A, b, rcond=None)
    return p


def same_pitch(f1, f2, explained=None):
    r = f1 / f2
    if any(abs(r / q - 1) < 0.07 for q in (1.0, 2.0, 0.5)):
        return True
    if explained is not None and (explained(f1, f2) >= 0.5 or explained(f2, f1) >= 0.5):
        return True
    return False


def fix_quality(p, cs, sigma_deg=2.5):
    """Expected range error from geometry: R^2 * sigma / B_perp (B_perp = spread of the used arrays seen
    from the target)."""
    o = np.mean(cs, 0)
    d = p - o
    R = float(np.linalg.norm(d))
    if R < 1e-6:
        return R, 0.0, 'accurate'
    uh = d / R
    B = 0.0
    for ci, cj in itertools.combinations(cs, 2):
        v = ci - cj
        B = max(B, float(np.linalg.norm(v - (v @ uh) * uh)))
    s = math.radians(sigma_deg)
    sr = R * R * s / max(B, 0.05) / math.sqrt(max(1, len(cs) - 1))
    q = 'accurate' if sr <= max(2.0, 0.12 * R) else ('rough' if sr <= 0.5 * R else 'direction')
    return R, sr, q


def associate(dets, centers, res_gate_deg=4.0, explained=None, require_two=True, max_range=2000.0):
    """dets: {array: [ {u, f0, score, ...}, ...]}  centers: {array: xyz}.
    Returns targets: dicts with p (xyz or None), u (unit dir from C), arrays, f0, score, quality, sigma_m."""
    names = [n for n in dets if dets[n]]
    combos = []
    o_ref = np.mean([centers[n] for n in centers], 0) if centers else np.zeros(3)
    for k in range(min(len(names), 4), 1, -1):          # all arrays first, then smaller groups (>= 2)
        for arrs in itertools.combinations(names, k):
            for pick in itertools.product(*[range(len(dets[n])) for n in arrs]):
                ds = [dets[n][i] for n, i in zip(arrs, pick)]
                if not all(same_pitch(a['f0'], b['f0'], explained) for a, b in itertools.combinations(ds, 2)):
                    continue
                cs = [centers[n] for n in arrs]
                us = [d['u'] for d in ds]
                p = ls_point(cs, us)
                res = [ang(u, p - c) for u, c in zip(us, cs)]
                pc = p - o_ref
                valid = p[1] > 0.3 and np.linalg.norm(pc) < max_range and max(res) < res_gate_deg
                # nearly parallel rays (long range): still the same drone if the directions agree
                par = max(ang(a, b) for a, b in itertools.combinations(us, 2)) < res_gate_deg
                if not valid and not par:
                    continue
                score = sum(d['score'] for d in ds)
                combos.append(dict(arrs=arrs, pick=pick, ds=ds, p=p if valid else None, res=max(res) if valid else 0.0,
                                   k=k, score=score))
    combos.sort(key=lambda c: (-c['k'], c['res'] - 0.05 * c['score']))
    used = set()
    targets = []
    for c in combos:
        keys = {(n, i) for n, i in zip(c['arrs'], c['pick'])}
        if keys & used:
            continue
        used |= keys
        cs = [centers[n] for n in c['arrs']]
        u_mean = np.mean([d['u'] for d in c['ds']], 0)
        u_mean /= np.linalg.norm(u_mean)
        t = dict(arrays=list(c['arrs']), f0=float(np.median([d['f0'] for d in c['ds']])), score=float(c['score']),
                 n=c['k'], dets=c['ds'], match=_mean([d.get('match') for d in c['ds']]),
                 p_drone=_mean([d.get('p_drone') for d in c['ds']]),
                 level_db=float(np.mean([d['level_db'] for d in c['ds']])))
        if c['p'] is not None:
            R, sr, q = fix_quality(c['p'], cs)
            t.update(p=c['p'], sigma_m=sr, quality=q)
        else:
            t.update(p=None, sigma_m=None, quality='direction')
        o = o_ref
        t['u'] = (t['p'] - o) / np.linalg.norm(t['p'] - o) if t['p'] is not None else u_mean
        targets.append(t)
    if not require_two:
        for n in names:
            for i, d in enumerate(dets[n]):
                if (n, i) not in used:
                    targets.append(dict(arrays=[n], f0=d['f0'], score=d['score'], n=1, dets=[d], p=None,
                                        sigma_m=None, quality='single', u=d['u'], match=d.get('match'),
                                        p_drone=d.get('p_drone'),
                                        level_db=d['level_db']))
    # the same drone found twice (e.g. pitch 125 and 250 Hz combos) -> keep the stronger
    out = []
    for t in sorted(targets, key=lambda t: (-t['n'], -t['score'])):
        # one target per direction: other pitches of the same drone (sub-harmonics, 247 vs 251 Hz ...) land
        # within a few degrees of the strong one
        if any(ang(t['u'], o['u']) < 8 or (ang(t['u'], o['u']) < 15 and same_pitch(t['f0'], o['f0'], explained))
               for o in out):
            continue
        out.append(t)
    return out


def associate_node(dets, merge_deg=15.0, explained=None, normals=None, ghost_deg=12.0):
    """360-degree node: all plates sit on one mast, so there is no triangulation - every target is a DIRECTION.
    Detections of different plates that point the same way (within merge_deg) with the same pitch are ONE
    target (a drone at a seam between two plates is heard by both); two pitches of the same drone from the
    same plate within 8 deg are also merged. Returns targets in the same format as associate().
    normals: {array: plate normal}. A flat plate hears a source BEHIND it as if it were at the mirror direction
    in FRONT of it ("ghost"). A detection is dropped as a ghost when it is the mirror image (through its own plate)
    of a same-pitch detection of another plate that lies behind it, and no other plate confirms its direction."""
    alld = sorted([d for v in dets.values() for d in v], key=lambda d: -d['score'])
    if normals:
        # ghost test is geometric only: different plates often lock on different harmonics of the same drone
        keep = []
        for d in alld:
            nw = np.asarray(normals[d['array']], float)
            ud = np.asarray(d['u'], float)
            ghost = False
            for s in alld:
                if s is d or s['array'] == d['array']:
                    continue
                us = np.asarray(s['u'], float)
                if us @ nw > -0.1:                      # s is not behind d's plate
                    continue
                if ang(us - 2 * (us @ nw) * nw, ud) < ghost_deg and \
                        not any(q['array'] not in (d['array'], s['array']) and not q.get('focused')
                                and ang(q['u'], ud) < ghost_deg for q in alld):
                    ghost = True
                    break
            if not ghost:
                keep.append(d)
        alld = keep

    def weight(q):
        """Trust a plate more the more directly it faces the source (near +-70 deg the plate's estimate is pulled
        to its edge); seams (60 deg off both plates) get equal weights -> average."""
        if not normals:
            return q['score']
        n = np.asarray(normals[q['array']], float)
        u = np.asarray(q['u'], float)
        c = (u[0] * n[0] + u[1] * n[1]) / (math.hypot(u[0], u[1]) * math.hypot(n[0], n[1]) + 1e-9)
        return q['score'] * max(c, 0.02) ** 6

    clusters = []
    for d in alld:
        u = np.asarray(d['u'], float)
        home = None
        for c in clusters:
            a = ang(u, c['u'])
            if d['array'] in c['arrays']:
                if min(ang(u, q['u']) for q in c['ds'] if q['array'] == d['array']) < 8.0:
                    home = c      # same plate, same direction: another harmonic of the same drone
                    break
                continue
            if d['array'] not in c['arrays'] and a < merge_deg and \
                    (a < 6.0 or any(same_pitch(d['f0'], q['f0'], explained) for q in c['ds'])):
                home = c
                break
        if home is None:
            clusters.append(dict(ds=[d], arrays=[d['array']], u=u / np.linalg.norm(u)))
            continue
        if d['array'] not in home['arrays']:
            home['ds'].append(d)
            home['arrays'].append(d['array'])
            w = np.array([weight(q) for q in home['ds']])
            m = (np.array([q['u'] for q in home['ds']]) * w[:, None]).sum(0)
            home['u'] = m / np.linalg.norm(m)
    out = []
    for c in clusters:
        ds = c['ds']
        best = ds[0]
        out.append(dict(arrays=list(c['arrays']), f0=float(best['f0']),
                        score=float(best['score'] + 0.5 * sum(q['score'] for q in ds[1:])), n=len(ds), dets=ds,
                        match=_mean([q.get('match') for q in ds]), p_drone=_mean([q.get('p_drone') for q in ds]),
                        level_db=float(max(q['level_db'] for q in ds)), p=None, sigma_m=None,
                        quality='direction', u=c['u']))
    return out


PITCH_RATIOS = (1.0, 2.0, 0.5, 3.0, 1 / 3, 1.5, 2 / 3)


def pitch_related(f1, f2, tol=0.03):
    """same drone: same blade-pass pitch, or a simple harmonic ratio (plates often lock on different harmonics)."""
    r = f1 / f2
    return any(abs(r / q - 1) < tol for q in PITCH_RATIOS)


def suppress_echoes(targets, focus=None, tol=0.03, cont_deg=12.0):
    """ONE drone = ONE pitch. Walls, ground and buildings return copies of the drone sound from other directions;
    every copy has exactly the same blade pitch. Of a group of pitch-related targets only the strongest is kept
    (the direct sound); a target that continues a LOCKED track gets a bonus so the lock does not jump to a
    momentarily louder echo. Different drones have different pitch and are all kept.
    Returns (kept, echoes)."""
    def strength(tg):
        s = tg['score']
        if focus and any(ang(tg['u'], np.asarray(fc['u'], float)) < cont_deg and fc.get('f0')
                         and pitch_related(tg['f0'], fc['f0'], 0.06) for fc in focus):
            s *= 1.6
        return s
    kept, echoes = [], []
    for tg in sorted(targets, key=lambda q: -strength(q)):
        if any(pitch_related(tg['f0'], k['f0'], tol) and ang(tg['u'], k['u']) > 6.0 for k in kept):
            tg['echo'] = True
            echoes.append(tg)
        else:
            kept.append(tg)
    return kept, echoes


def _mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


# ============================================================ 3D tracker
class Track3D:
    _next = 1

    def __init__(self, tg, t):
        self.id = Track3D._next
        Track3D._next += 1
        self.p = None if tg['p'] is None else np.array(tg['p'], float)
        self.u = np.array(tg['u'], float)
        self.f0, self.score, self.quality, self.sigma = tg['f0'], tg['score'], tg['quality'], tg['sigma_m']
        self.arrays, self.match, self.level = tg['arrays'], tg.get('match'), tg['level_db']
        self.p_drone = tg.get('p_drone')
        self.range_loud = tg.get('range_loud')
        self.hits, self.miss = 1, 0
        self.hist = [(t, None if self.p is None else self.p.copy(), self.u.copy())]
        self.confirmed = False
        self.t = t
        self.v = np.zeros(3)
        self.t_seen = t

    def predict(self, t):
        """Where the target should be now (constant velocity, speed limited to 25 m/s)."""
        if self.p is None:
            return None
        v = self.v
        sp = float(np.linalg.norm(v))
        if sp > 25:
            v = v * 25 / sp
        return self.p + v * min(max(t - self.t, 0.0), 3.0)

    HOLD_FRAMES = 4                 # set by Tracker3D from the hold time in seconds

    def hold_frames(self):
        """How many missed updates a LOCKED target survives (short dropouts are bridged, a drone that stops
        disappears after the hold time)."""
        return self.HOLD_FRAMES if self.confirmed else 2     # was 1: a weak (untrained) drone may miss a frame before it is confirmed


class Tracker3D:
    def __init__(self, confirm=3, max_miss=8, gate_deg=10.0, alpha=0.5, hold_s=1.0, hop_s=0.25, strong=None):
        self.tracks, self.confirm, self.max_miss, self.gate, self.a = [], confirm, max_miss, gate_deg, alpha
        Track3D.HOLD_FRAMES = max(1, int(round(hold_s / hop_s)))
        self.strong = strong        # score that confirms after 2 hits instead of `confirm` (fast alarm)

    def focus(self, t):
        """Locked targets the detector must concentrate on (predicted position, pitch, how long missing)."""
        out = []
        for tr in self.tracks:
            if not tr.confirmed:
                continue
            out.append(dict(id=tr.id, p=tr.predict(t), u=tr.u.copy(), f0=tr.f0, miss=tr.miss))
        return out

    def update(self, targets, t):
        used = set()
        for tr in sorted(self.tracks, key=lambda x: (-x.confirmed, -x.hits)):
            best, bd = None, self.gate + (2.0 * tr.miss if tr.confirmed else 0.0)   # window grows while missing
            pp = tr.predict(t)
            for i, tg in enumerate(targets):
                if i in used:
                    continue
                d = ang(tr.u, tg['u'])
                if pp is not None and tg['p'] is not None:
                    R = float(np.linalg.norm(tg['p']))
                    if np.linalg.norm(pp - tg['p']) > max(5.0, 0.4 * R) + 2.0 * tr.miss:
                        continue
                if d < bd:
                    best, bd = i, d
            if best is None:
                tr.miss += 1
                tr.score *= 0.85
                continue
            tg = targets[best]
            used.add(best)
            a = self.a
            dt = max(t - tr.t, 1e-3)
            if tg['p'] is not None:
                newp = np.array(tg['p'], float)
                if tr.p is not None:
                    pred = tr.p + tr.v * dt
                    upd = (1 - a) * pred + a * newp
                    tr.v = 0.8 * tr.v + 0.2 * (upd - tr.p) / dt
                    tr.p = upd
                else:
                    tr.p = newp
            elif tr.p is not None and tg['quality'] == 'direction':
                tr.p = None
            tr.u = (1 - a) * tr.u + a * np.array(tg['u'], float)
            tr.u /= np.linalg.norm(tr.u)
            f_ok = any(abs(tg['f0'] / tr.f0 / q - 1) < 0.10 for q in (1.0, 2.0, 0.5)) if tr.f0 else True
            tr.hits = tr.hits + 1 if f_ok else tr.hits + (1 if tr.p is not None and tg["p"] is not None else 0)   # same place = same drone, even if another harmonic was picked
            tr.miss = 0
            tr.f0, tr.quality, tr.sigma, tr.arrays, tr.level = tg['f0'], tg['quality'], tg['sigma_m'], tg['arrays'], tg['level_db']
            if tg.get('range_loud') is not None:
                tr.range_loud = tg['range_loud'] if getattr(tr, 'range_loud', None) is None else \
                    0.7 * tr.range_loud + 0.3 * tg['range_loud']
            tr.score = 0.6 * tr.score + 0.4 * tg['score']
            if tg.get('p_drone') is not None:
                tr.p_drone = tg['p_drone'] if tr.p_drone is None else 0.75 * tr.p_drone + 0.25 * tg['p_drone']
            if tg.get('match') is not None:
                tr.match = tg['match'] if tr.match is None else 0.7 * tr.match + 0.3 * tg['match']
            tr.t = t
            tr.t_seen = t
            tr.hist.append((t, None if tr.p is None else tr.p.copy(), tr.u.copy()))
            del tr.hist[:-160]
            if tr.hits >= self.confirm or (self.strong and tr.hits >= 2 and tr.score >= self.strong):
                tr.confirmed = True
        for i, tg in enumerate(targets):
            if i not in used:
                self.tracks.append(Track3D(tg, t))
        self.tracks = [tr for tr in self.tracks if tr.miss <= tr.hold_frames()]
        # two locked tracks on the same drone -> keep the older one
        keep = []
        for tr in sorted(self.tracks, key=lambda x: (-x.confirmed, -x.hits)):
            if tr.confirmed and any(o.confirmed and ang(o.u, tr.u) < 6 for o in keep):
                continue
            keep.append(tr)
        self.tracks = keep
        return self.tracks
