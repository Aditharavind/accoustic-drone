"""Physics-based synthetic multirotor drone sound, rendered for the 9-channel array input.

Covers the market, not just the two recorded drones: FPV/racing, mini/consumer, prosumer,
enterprise, large hexa/agricultural, heavy-lift octo (incl. coaxial), cinewhoop, fixed-wing/VTOL.

Per drone (all random, per sample):
  rotors R (4/6/8), blades B (2/3/...), hover blade-pass frequency BPF from the class range
  per-rotor RPM spread (rotors never run at exactly the same speed -> several close combs)
  per-rotor RPM wobble from attitude control (0.2-6 Hz, 0.2-3 %) + optional manoeuvre ramp
  Doppler (radial speed up to +-20 m/s)
  tones: BPF harmonics k*BPF_i(t) with roll-off k^-alpha and per-harmonic jitter
         shaft-rate (1/rev) harmonics from blade/prop imbalance, 10-30 dB below BPF
         motor electrical tones at pole_pairs x shaft rate, 15-40 dB below BPF
  broadband rotor noise: band-pass shaped, amplitude-modulated at the BPF
  air absorption for a random distance (ISO 9613-1), so far drones lose upper harmonics
  array rendering: 8 mics at random positions within a 5-30 cm radius, plane wave from a
  random direction (fractional delays) -> coherent across mics; ch0 = their mean (sum beam)
Class parameter ranges are engineering estimates from rotor size / RPM physics; they are
refined from the literature in reports/ (see CONTEXT.md).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .augment import absorption_db_per_m

FS = 16000
C_SOUND = 343.0

# name: rotor counts, blade counts, hover BPF range (Hz), sampling weight
CLASSES = {
    # hover BPF ranges from reports/Drone acoustic signatures by class.md (measured where available)
    "fpv_racing": dict(rotors=[4], blades=[2, 3, 4], bpf=(400.0, 1500.0), w=1.0),        # 5in 6S hover ~500-650, full throttle ~1.5k
    "cinewhoop": dict(rotors=[4], blades=[3, 4, 5], bpf=(380.0, 750.0), w=0.6),          # ducted, Avata 2 ~450-600
    "mini_consumer": dict(rotors=[4], blades=[2], bpf=(160.0, 380.0), w=1.0),            # Mini/Mavic 175-365
    "prosumer": dict(rotors=[4], blades=[2], bpf=(150.0, 300.0), w=1.0),                 # Phantom 180-200 hover, ~265-276 recorded
    "enterprise": dict(rotors=[4, 6], blades=[2], bpf=(80.0, 200.0), w=1.0),             # M300 ~95, M30 83-140, mid-lift 150-177
    "large_hexa_agri": dict(rotors=[6, 8], blades=[2, 3], bpf=(25.0, 95.0), w=1.0),      # Agras 54in ~27-36, 30in 68-89
    "heavy_octo": dict(rotors=[8], blades=[2], bpf=(25.0, 90.0), w=0.7),                 # coax X8 heavy-lift
    "fixed_wing_vtol": dict(rotors=[1, 2, 5], blades=[2, 3], bpf=(90.0, 350.0), w=0.5,  # pusher prop (+4 lift rotors for VTOL)
                            shaft_db=(-14.0, -3.0)),                                      # strong 1/rev = piston firing tone
}
NAMES = list(CLASSES)


def set_class_params(overrides: dict):
    """Refine class ranges from research (dict name -> partial dict)."""
    for k, v in overrides.items():
        CLASSES.setdefault(k, dict(rotors=[4], blades=[2], bpf=(100.0, 300.0), w=1.0)).update(v)
    NAMES[:] = list(CLASSES)


def _smooth_noise(B, T, n_knots, device, gen):
    k = torch.randn(B, 1, n_knots, device=device, generator=gen)
    return torch.nn.functional.interpolate(k, size=T, mode="linear", align_corners=True).squeeze(1)


def _u(shape, lo, hi, device, gen):
    return torch.empty(shape, device=device).uniform_(lo, hi, generator=gen)


@torch.no_grad()
def synth_mono(B: int, T: int, device="cpu", seed: int | None = None, classes: list[str] | None = None,
               mono: str = "v4"):
    """Mono drone source signals [B, T] (unit RMS) + sampled parameters. Vectorised per drone."""
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) if seed is not None else int(np.random.randint(2**31)))
    rng = np.random.default_rng(int(seed) if seed is not None else None)
    names = classes or NAMES
    w = np.array([CLASSES[n]["w"] for n in names], float)
    cls = rng.choice(len(names), B, p=w / w.sum())
    t = torch.arange(T, device=device, dtype=torch.float32) / FS
    f = torch.fft.rfftfreq(T, 1 / FS, device=device)
    out = torch.zeros(B, T, device=device)
    meta = dict(cls=[names[c] for c in cls], bpf=[], rotors=[], blades=[])
    nyq = FS / 2 * 0.95
    for b in range(B):
        P = CLASSES[names[cls[b]]]
        R = int(rng.choice(P["rotors"]))
        Bl = int(rng.choice(P["blades"]))
        lo, hi = P["bpf"]
        bpf0 = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        meta["bpf"].append(bpf0)
        meta["rotors"].append(R)
        meta["blades"].append(Bl)
        spread = rng.uniform(0.003, 0.06)        # per-rotor RPM differences (up to ~15 % measured)
        wob = rng.uniform(0.005, 0.03)           # attitude-control jitter 0.5-3 %
        knots = int(np.clip(rng.uniform(0.5, 10.0) * T / FS * 2, 2, 400))
        ramp = rng.uniform(-0.08, 0.08) if rng.random() < 0.3 else 0.0
        v = rng.uniform(-20, 20) if rng.random() < 0.5 else 0.0
        dop = 1.0 / (1.0 - v / C_SOUND)
        alpha = rng.uniform(0.7, 1.8) if mono == "v4" else rng.uniform(0.3, 1.4)  # v4: parity with real 2-4 kHz
        common = _smooth_noise(1, T, knots, device, gen) * wob * 0.6                  # [1, T]
        own = _smooth_noise(R, T, knots, device, gen) * wob                           # [R, T]
        rel = 1 + rng.normal(0, spread, R)
        if R >= 4 and rng.random() < 0.3:        # forward flight: front rotors slower, rear faster (NASA/IJERPH)
            h = R // 2
            rel[:h] *= 1 - rng.uniform(0.03, 0.14)
            rel[h:] *= 1 + rng.uniform(0.02, 0.06)
        f_r = torch.tensor(bpf0 * rel * dop, device=device, dtype=torch.float32)
        inst = f_r[:, None] * (1 + common + own + ramp * (t / t[-1] - 0.5)[None, :])  # [R, T] instantaneous BPF
        phase = 2 * math.pi * torch.cumsum(inst, 1) / FS                              # [R, T]
        K = int(min(40, nyq / float(f_r.max())))
        k = torch.arange(1, K + 1, device=device, dtype=torch.float32)
        # measured shape: first 3-6 harmonics roughly equal, then a 7-13 dB step and slow decay
        plat = int(rng.integers(3, 7))
        env = torch.where(k <= plat, k ** (-alpha * 0.25),
                          plat ** (-alpha * 0.25) * 10 ** (-rng.uniform(7, 13) / 20) * (k / plat) ** (-alpha))
        amp = env[:, None] * torch.pow(10.0, torch.randn(K, R, device=device, generator=gen) * 4 / 20)
        th = _u((K, R, 1), 0, 2 * math.pi, device, gen)
        sig = (amp[:, :, None] * torch.cos(k[:, None, None] * phase[None] + th)).sum((0, 1))
        # shaft-rate (1/rev) family between BPF harmonics: blade / prop imbalance
        J = [j for j in range(1, 3 * Bl + 1) if j % Bl and j * float(f_r.max()) / Bl < nyq]
        if J:
            jj = torch.tensor(J, device=device, dtype=torch.float32)
            a_s = 10 ** (rng.uniform(*P.get("shaft_db", (-30.0, -10.0))) / 20) * jj ** (-0.5)
            ths = _u((len(J), R, 1), 0, 2 * math.pi, device, gen)
            sig += (a_s[:, None, None] * torch.cos(jj[:, None, None] * phase[None] / Bl + ths)).sum((0, 1))
        # motor electrical tones: pole pairs x shaft rate (+2 harmonics)
        pp = int(rng.choice([6, 7, 11, 12, 14]))
        mdb = rng.uniform(-40, -15)
        for m in range(1, 4):
            if m * pp * float(f_r.max()) / Bl < nyq:
                sig += (10 ** ((mdb - 6 * (m - 1)) / 20) * torch.cos(m * pp * phase / Bl + _u((R, 1), 0, 6.28, device, gen))).sum(0)
        # motor-case vibration tones, 2-6 kHz, locked to shaft rate (strongest with 2-blade props)
        shaft = float(f_r.mean()) / Bl
        for _ in range(int(rng.integers(0, 3))):
            order = max(1, round(rng.uniform(2000, 6000) / shaft))
            if order * float(f_r.max()) / Bl < nyq:
                g = (rng.uniform(-40, -22) if mono == "v4" else rng.uniform(-30, -12)) + (6 if Bl == 2 else -6)
                sig += (10 ** (g / 20) * torch.cos(order * phase / Bl + _u((R, 1), 0, 6.28, device, gen))).sum(0)
        sig = sig / sig.std().clamp(min=1e-9)
        # broadband rotor noise, band-shaped and amplitude-modulated at the BPF
        Nf = torch.fft.rfft(torch.randn(T, device=device, generator=gen))
        fc = rng.uniform(600, 5000)              # broadband hump 0.6-6 kHz
        shape = (f / fc).clamp(min=1e-3) / (1 + (f / fc) ** 3)
        bb = torch.fft.irfft(Nf * shape, n=T)
        bb = bb / bb.std().clamp(min=1e-9)
        bb = bb * (1 + rng.uniform(0.1, 0.6) * torch.cos(2 * math.pi * bpf0 * t))
        sig = sig + 10 ** (rng.uniform(-15, 0) / 20) * bb
        sig = sig * (1 + 0.15 * _smooth_noise(1, T, 4, device, gen)[0])
        # v4: random high-frequency roll-off (rotor-plane directivity, ground effect, turbulence): real drones
        # arrive at the array with little 2-4 kHz tonal energy above the background (parity check)
        if mono == "v4":
            fc_hf = float(np.exp(rng.uniform(np.log(600.0), np.log(4000.0))))
            order = float(rng.choice([1.0, 2.0]))
            Sg = torch.fft.rfft(sig) / (1 + (f / fc_hf) ** order)
            sig = torch.fft.irfft(Sg, n=T)
        out[b] = sig / sig.std().clamp(min=1e-9)
    return out, meta


# v4 distance mixture (CONTEXT.md 11 A1): near / medium / far, so full-band near-field combs AND
# absorbed far-field combs are both seen (log-uniform 5..600 m had a ~55 m median)
DIST_MIX = ((0.50, 5.0, 50.0), (0.35, 50.0, 200.0), (0.15, 200.0, 600.0))
REALISM = dict(n_pool=128, aperture=(0.15, 0.40), gain_db=1.5, pos_err_m=0.01, phase_sigma=(0.3, 0.7),
               phase_ref_hz=350.0, alt_m=(3.0, 120.0))


def _distances(B, max_dist_m, dev, gen):
    if max_dist_m is not None:
        return torch.exp(_u((B,), math.log(5.0), math.log(max_dist_m), dev, gen))
    r = torch.rand(B, device=dev, generator=gen)
    d = torch.empty(B, device=dev)
    acc = 0.0
    for p, lo, hi in DIST_MIX:
        m = (r >= acc) & (r < acc + p)
        d[m] = torch.exp(_u((int(m.sum()),), math.log(lo), math.log(hi), dev, gen))
        acc += p
    d[r >= acc] = 600.0
    return d


@torch.no_grad()
def render_array(mono: torch.Tensor, n_mics: int = 8, max_dist_m: float | None = None, gen=None,
                 realism: dict | None = REALISM) -> torch.Tensor:
    """Mono [B, T] -> array input [B, 1 + n_mics, T] matching the real 128-mic array input:
    ch0 = mean of a 128-mic virtual pool (sum beam), ch1..8 = 8 mics of that pool with gain / position errors
    and frequency-growing phase decorrelation (scattering, turbulence, multipath), so high-frequency coherence
    is low as in real recordings. Air absorption over the distance; elevation from altitude and distance
    (far drones are low on the horizon). max_dist_m=None -> DIST_MIX, else log-uniform 5..max_dist_m.
    realism=None -> old v3 rendering (8 mics, ch0 = their mean)."""
    B, T = mono.shape
    dev = mono.device
    d = _distances(B, max_dist_m if (max_dist_m is not None or realism is not None) else 600.0, dev, gen)
    f = np.fft.rfftfreq(T, 1 / FS)
    a = torch.tensor(absorption_db_per_m(f), device=dev, dtype=torch.float32)
    X = torch.fft.rfft(mono.float(), dim=-1) * torch.pow(10.0, -(a[None, :] * d[:, None]) / 20)
    fr = torch.tensor(f, device=dev, dtype=torch.float32)
    az = _u((B,), 0, 2 * math.pi, dev, gen)
    if realism is None:
        rad = _u((B, 1), 0.05, 0.30, dev, gen)
        ang = _u((B, n_mics), 0, 2 * math.pi, dev, gen)
        rr = rad * torch.sqrt(_u((B, n_mics), 0, 1, dev, gen))
        pos = torch.stack([rr * torch.cos(ang), rr * torch.sin(ang)], -1)
        el = _u((B,), 0, 0.5 * math.pi, dev, gen)
        u = torch.stack([torch.cos(az) * torch.cos(el), torch.sin(az) * torch.cos(el)], -1)
        tau = (pos * u[:, None, :]).sum(-1) / C_SOUND
        mics = torch.fft.irfft(X[:, None, :] * torch.exp(-2j * math.pi * fr[None, None, :] * tau[:, :, None]), n=T, dim=-1)
        x = torch.cat([mics.mean(1, keepdim=True), mics], 1)
        return x / x[:, 1:].pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp(min=1e-9)
    R = realism
    P = R["n_pool"]
    lo, hi = R["alt_m"]
    h = lo + (torch.minimum(d * 0.95, torch.full_like(d, hi)) - lo).clamp(min=0) * _u((B,), 0, 1, dev, gen)
    el = torch.asin((h / d).clamp(max=1.0))
    u = torch.stack([torch.cos(az) * torch.cos(el), torch.sin(az) * torch.cos(el)], -1)  # horizontal slowness dir
    rad = _u((B, 1), *R["aperture"], dev, gen)
    ang = _u((B, P), 0, 2 * math.pi, dev, gen)
    rr = rad * torch.sqrt(_u((B, P), 0, 1, dev, gen))
    pos = torch.stack([rr * torch.cos(ang), rr * torch.sin(ang)], -1)  # [B, P, 2] true positions
    pos = pos + torch.randn(B, P, 2, device=dev, generator=gen) * R["pos_err_m"]  # unknown position errors
    tau = (pos * u[:, None, :]).sum(-1) / C_SOUND  # [B, P]
    sig = _u((B, 1, 1), *R["phase_sigma"], dev, gen) * (fr / R["phase_ref_hz"])[None, None, :]
    nk = 64
    # every pool mic gets gain error + smooth frequency-growing phase decorrelation; ch0 = mean of all 128,
    # ch1..8 = the first 8 pool mics (so ch0 really is the mean of mics like ch1..8)
    beam = torch.zeros(B, X.shape[1], device=dev, dtype=torch.complex64)
    H8 = None
    for i in range(0, P, 16):
        k = min(16, P - i)
        g = torch.pow(10.0, torch.randn(B, k, 1, device=dev, generator=gen) * R["gain_db"] / 20)
        knots = torch.randn(B * k, 1, nk, device=dev, generator=gen)
        ph = torch.nn.functional.interpolate(knots, size=X.shape[1], mode="linear", align_corners=True).reshape(B, k, -1)
        Hc = g * torch.exp(-2j * math.pi * fr[None, None, :] * tau[:, i:i + k, None] + 1j * sig * ph)
        beam += Hc.sum(1)
        if i == 0:
            H8 = Hc[:, :n_mics]
        del Hc, ph, knots
    ch0 = torch.fft.irfft(X * beam / P, n=T, dim=-1)
    mics = torch.fft.irfft(X[:, None, :] * H8, n=T, dim=-1)
    x = torch.cat([ch0[:, None], mics], 1)
    return x / x[:, 1:].pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp(min=1e-9)


class SynthBank:
    """Pre-generated mono drone clips in host RAM; draw() crops + renders on the GPU per batch."""

    def __init__(self, n: int, length: int, device="cpu", seed: int = 0, chunk: int = 256, realism="v4"):
        self.realism = REALISM if realism == "v4" else None
        clips, self.meta = [], dict(cls=[], bpf=[], rotors=[], blades=[])
        for i in range(0, n, chunk):
            m, md = synth_mono(min(chunk, n - i), length, device=device, seed=seed * 100003 + i, mono=realism)
            clips.append(m.half().cpu())
            for k in self.meta:
                self.meta[k] += md[k]
        self.clips = torch.cat(clips)
        self.dev = device

    def draw(self, n: int, length: int) -> torch.Tensor:
        idx = torch.randint(0, len(self.clips), (n,))
        L = self.clips.shape[1]
        s = torch.randint(0, L - length + 1, (n,))
        x = torch.stack([self.clips[i, j:j + length] for i, j in zip(idx.tolist(), s.tolist())])
        return render_array(x.to(self.dev).float(), realism=self.realism)


@torch.no_grad()
def mains_hum(n: int, T: int, device="cpu", realism="v4") -> torch.Tensor:
    """Hard negative: perfectly stable 50/60 Hz harmonic comb (generators, transformers, power lines)."""
    t = torch.arange(T, device=device, dtype=torch.float32) / FS
    f0 = torch.tensor(np.random.choice([50.0, 60.0], n) * (1 + np.random.uniform(-0.001, 0.001, n)),
                      device=device, dtype=torch.float32)
    k = torch.arange(1, 41, device=device, dtype=torch.float32)
    amp = k[None, :] ** -torch.empty(n, 1, device=device).uniform_(0.3, 1.5) * \
        (torch.rand(n, 40, device=device) < 0.7).float()
    ph = torch.rand(n, 40, 1, device=device) * 6.283
    fk = f0[:, None] * k[None, :]
    amp = amp * (fk < FS / 2 * 0.95).float()
    m = (amp[:, :, None] * torch.cos(2 * math.pi * fk[:, :, None] * t[None, None, :] + ph)).sum(1)
    return render_array(m / m.std(1, keepdim=True).clamp(min=1e-9), max_dist_m=50.0,
                        realism=dict(REALISM, alt_m=(1.0, 10.0)) if realism == "v4" else None)
