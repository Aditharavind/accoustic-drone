"""Send SkyEar360 array packets over UDP, to test live.py without the hardware.

From a recording (session folder with A8.pkt / B2.pkt / C9.pkt, records = float64 time + 1040 B packet):
    python replay_udp.py --session data/.../0004_drone_181344 --ports A8=5001,B2=5002,C9=5003
    python replay_udp.py --session DIR --port 5000 --loopback_src      # shared port, src 127.0.0.8/.2/.9
Synthetic packets (rotor-like harmonic comb + noise, correct format and counters):
    python replay_udp.py --synthetic --ports A8=5001,B2=5002,C9=5003 --loss 0.02 --duration 30
    python replay_udp.py --synthetic --write_pkt OUT_DIR --duration 6   # write a .pkt session instead

Pacing: --pace fixed (4000 packets/s per array) or --pace timestamps (recorded arrival times),
both scaled by --speed. On exit prints one JSON summary line (sent / dropped / counters per array).
With --loopback_src each array's socket is bound to 127.0.0.<last octet of its real IP>, so live.py
can tell the arrays apart on one port: live.py --port 5000 --ips A8=127.0.0.8,B2=127.0.0.2,C9=127.0.0.9
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skyear.pkt import FS, N_MIC, PKT_BYTES, PKT_PER_S, REC, SAMPLES_PER_PKT  # noqa: E402

ARRAYS = ("A8", "B2", "C9")
LOOPBACK = {"A8": "127.0.0.8", "B2": "127.0.0.2", "C9": "127.0.0.9"}
HDR2 = np.array([0xEB, 0x90, 0x3F, 0x01, 0, 0, 0, 0], np.uint8)
SYNC = np.array([0xEB, 0x90, 0x55, 0xCC], np.uint8)
CHUNK = 400  # packets per generated / read chunk (100 ms)


def log(*a):
    print("[replay]", *a, file=sys.stderr, flush=True)


def parse_map(s):
    out = {}
    for part in (s or "").split(","):
        if part.strip():
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def make_packets(counters: np.ndarray, audio: np.ndarray) -> np.ndarray:
    """counters [n] (uint32), audio int16 [n, 4, 128] -> raw packets uint8 [n, 1040]."""
    n = len(counters)
    p = np.empty((n, PKT_BYTES), np.uint8)
    p[:, :4] = SYNC
    p[:, 4:8] = (np.asarray(counters, np.int64) % (1 << 32)).astype("<u4").view(np.uint8).reshape(n, 4)
    p[:, 8:16] = HDR2
    p[:, 16:] = np.ascontiguousarray(audio, dtype="<i2").view(np.uint8).reshape(n, -1)
    return p


class SynthSource:
    """Endless synthetic array: harmonic comb (f0 with slow RPM wobble) coherent on all mics
    + independent Gaussian noise per mic; optional random and burst packet loss."""

    def __init__(self, name, f0=180.0, n_harm=8, tone_amp=300.0, noise_amp=100.0, start_counter=0, loss=0.0,
                 burst_every_s=0.0, burst_pkts=0, tone_on=0.0, tone_off=float("inf"), seed=0):
        self.name, self.f0, self.n_harm = name, f0, n_harm
        self.tone_amp, self.noise_amp = tone_amp, noise_amp
        self.counter = int(start_counter)
        self.loss, self.burst_every, self.burst_pkts = loss, burst_every_s, burst_pkts
        self.tone_on, self.tone_off = tone_on, tone_off
        self.rng = np.random.default_rng(seed)
        self.phase = 0.0
        self.i = 0  # packet index from start
        self.mic_gain = (1 + 0.05 * self.rng.standard_normal(N_MIC)).astype(np.float32)

    def chunk(self, n=CHUNK):
        """-> (packets uint8 [m, 1040] kept, rel_times [m] s, n_generated, n_dropped)."""
        ns = n * SAMPLES_PER_PKT
        t = (self.i * SAMPLES_PER_PKT + np.arange(ns)) / FS
        sig = np.zeros(ns, np.float32)
        if self.f0 > 0 and self.tone_amp > 0:
            inst = self.f0 * (1 + 0.01 * np.sin(2 * np.pi * 0.3 * t))
            ph = self.phase + 2 * np.pi * np.cumsum(inst) / FS
            self.phase = float(ph[-1] % (2 * np.pi))
            for k in range(1, self.n_harm + 1):
                sig += (self.tone_amp / k ** 0.5 * np.sin(k * ph + 0.7 * k)).astype(np.float32)
            sig *= ((t >= self.tone_on) & (t < self.tone_off)).astype(np.float32)
        x = sig[:, None] * self.mic_gain[None, :] + self.noise_amp * self.rng.standard_normal((ns, N_MIC), np.float32)
        audio = np.clip(np.round(x), -32768, 32767).astype(np.int16).reshape(n, SAMPLES_PER_PKT, N_MIC)
        idx = self.i + np.arange(n)
        keep = self.rng.random(n) >= self.loss
        if self.burst_every > 0 and self.burst_pkts > 0:
            period = int(self.burst_every * PKT_PER_S)
            keep &= ~((idx % period) >= period - self.burst_pkts)
        cnt = self.counter + np.arange(n)
        p = make_packets(cnt, audio)[keep]
        rel = idx[keep] / PKT_PER_S
        self.counter += n
        self.i += n
        return p, rel, n, int(n - keep.sum())


class FileSource:
    """Reads a .pkt file in chunks (memory-mapped). rel time = packet index / 4000 or recorded time."""

    def __init__(self, path, pace="fixed", t_ref=None, start_s=0.0, loop=False):
        self.rec = np.memmap(path, dtype=REC, mode="r")
        self.path, self.pace, self.loop = path, pace, loop
        self.i0 = min(int(start_s * PKT_PER_S), len(self.rec))
        self.i = self.i0
        self.t_ref = float(self.rec["t"][self.i0]) if t_ref is None else t_ref
        self.offset = 0.0  # added per loop pass
        self.name = os.path.splitext(os.path.basename(path))[0]

    def chunk(self, n=CHUNK):
        if self.i >= len(self.rec):
            if not self.loop or len(self.rec) <= self.i0:
                return None
            self.offset += (len(self.rec) - self.i0) / PKT_PER_S if self.pace == "fixed" else \
                float(self.rec["t"][-1] - self.rec["t"][self.i0]) + 1 / PKT_PER_S
            self.i = self.i0
        j = min(self.i + n, len(self.rec))
        r = self.rec[self.i:j]
        p = np.ascontiguousarray(r["p"])
        if self.pace == "timestamps":
            rel = r["t"].astype(np.float64) - self.t_ref + self.offset
        else:
            rel = (np.arange(self.i, j) - self.i0) / PKT_PER_S + self.offset
        self.i = j
        return p, rel, len(p), 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--session", help="folder with A8.pkt / B2.pkt / C9.pkt")
    src.add_argument("--synthetic", action="store_true", help="generate packets (tones + noise)")
    ap.add_argument("--arrays", default=",".join(ARRAYS), help="subset to send, e.g. A8,B2")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000, help="one shared destination port")
    ap.add_argument("--ports", default=None, help="one port per array, e.g. A8=5001,B2=5002,C9=5003")
    ap.add_argument("--src_ips", default=None, help="bind each array's socket to a source IP, A8=127.0.0.8,...")
    ap.add_argument("--loopback_src", action="store_true", help="= --src_ips A8=127.0.0.8,B2=127.0.0.2,C9=127.0.0.9")
    ap.add_argument("--speed", type=float, default=1.0, help="time factor (2 = twice real time)")
    ap.add_argument("--pace", default="fixed", choices=["fixed", "timestamps"])
    ap.add_argument("--start_s", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=0.0, help="seconds of signal to send (0 = all / forever)")
    ap.add_argument("--loop", action="store_true", help="loop the recording (counters jump back -> live resyncs)")
    # synthetic
    ap.add_argument("--f0", type=float, default=180.0, help="synthetic comb fundamental (0 = noise only)")
    ap.add_argument("--f0_step", type=float, default=0.0, help="per-array f0 offset (Hz) A8, B2 +step, C9 +2 step")
    ap.add_argument("--n_harm", type=int, default=8)
    ap.add_argument("--tone_amp", type=float, default=300.0, help="int16 counts per harmonic (k=1)")
    ap.add_argument("--noise_amp", type=float, default=100.0, help="int16 counts rms per mic")
    ap.add_argument("--tone_on", type=float, default=0.0)
    ap.add_argument("--tone_off", type=float, default=float("inf"))
    ap.add_argument("--loss", type=float, default=0.0, help="random packet loss fraction")
    ap.add_argument("--burst_every_s", type=float, default=0.0)
    ap.add_argument("--burst_pkts", type=int, default=0)
    ap.add_argument("--start_counter", type=int, default=None,
                    help="counter of the first packet of A8 (B2 +1e6, C9 +2e6, mod 2^32); default random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write_pkt", default=None, help="write a .pkt session folder instead of sending")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    names = [s.strip() for s in a.arrays.split(",") if s.strip()]
    rng = np.random.default_rng(a.seed)
    sources = {}
    if a.synthetic:
        base = int(rng.integers(0, 1 << 32)) if a.start_counter is None else a.start_counter
        for i, k in enumerate(names):
            sources[k] = SynthSource(k, f0=a.f0 + i * a.f0_step if a.f0 > 0 else 0.0, n_harm=a.n_harm,
                                     tone_amp=a.tone_amp, noise_amp=a.noise_amp,
                                     start_counter=(base + i * 1_000_000) % (1 << 32), loss=a.loss,
                                     burst_every_s=a.burst_every_s, burst_pkts=a.burst_pkts, tone_on=a.tone_on,
                                     tone_off=a.tone_off, seed=a.seed * 100 + i + 1)
    else:
        files = {k: os.path.join(a.session, f"{k}.pkt") for k in names}
        files = {k: p for k, p in files.items() if os.path.exists(p)}
        if not files:
            raise SystemExit(f"no {names} .pkt files in {a.session}")
        t_ref = None
        if a.pace == "timestamps":  # common reference keeps the arrays' relative timing
            t_ref = min(float(np.memmap(p, dtype=REC, mode="r")["t"][int(a.start_s * PKT_PER_S)])
                        for p in files.values())
        sources = {k: FileSource(p, a.pace, t_ref, a.start_s, a.loop) for k, p in files.items()}
    stats = {k: dict(sent=0, dropped=0, first_counter=None, last_counter=None) for k in sources}

    def note(k, p):
        if len(p):
            c = np.ascontiguousarray(p[[0, -1], 4:8]).view("<u4")[:, 0]
            if stats[k]["first_counter"] is None:
                stats[k]["first_counter"] = int(c[0])
            stats[k]["last_counter"] = int(c[1])
            stats[k]["sent"] += len(p)

    def summary():
        for k, s in stats.items():
            if s["first_counter"] is not None:
                span = (s["last_counter"] - s["first_counter"]) % (1 << 32) + 1
                s["missing_between_first_last"] = int(span - s["sent"])  # what a receiver should count as lost
        print(json.dumps(dict(arrays=stats)), flush=True)

    dur_pkts = int(a.duration * PKT_PER_S) if a.duration > 0 else None

    if a.write_pkt:  # offline: write a recording in the .pkt record format
        if dur_pkts is None:
            raise SystemExit("--write_pkt needs --duration")
        os.makedirs(a.write_pkt, exist_ok=True)
        t_wall = time.time()
        for k, s in sources.items():
            with open(os.path.join(a.write_pkt, f"{k}.pkt"), "wb") as f:
                done = 0
                while done < dur_pkts:
                    c = s.chunk(min(CHUNK, dur_pkts - done))
                    if c is None:
                        break
                    p, rel, ngen, ndrop = c
                    r = np.empty(len(p), REC)
                    r["t"], r["p"] = t_wall + rel, p
                    r.tofile(f)
                    note(k, p)
                    stats[k]["dropped"] += ndrop
                    done += ngen
        summary()
        return

    socks, dest = {}, {}
    src_ips = dict(LOOPBACK) if a.loopback_src else parse_map(a.src_ips)
    ports = {k: int(v) for k, v in parse_map(a.ports).items()} if a.ports else {}
    for k in sources:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20)
        if k in src_ips:
            s.bind((src_ips[k], 0))
        socks[k] = s
        dest[k] = (a.host, ports.get(k, a.port))
        log(f"{k}: -> {dest[k][0]}:{dest[k][1]}" + (f" from {src_ips[k]}" if k in src_ips else ""))

    stop = {"flag": False}

    def on_sig(signum, frame):
        stop["flag"] = True

    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)
    pend = {k: None for k in sources}  # (packets, rel_times, next index)
    gen = {k: 0 for k in sources}
    active = set(sources)
    max_lag = [0.0]
    t0 = time.monotonic() + 0.05
    while active and not stop["flag"]:
        now = (time.monotonic() - t0) * a.speed
        nxt = float("inf")
        for k in list(active):
            while True:
                if pend[k] is None or pend[k][2] >= len(pend[k][0]):
                    if dur_pkts is not None and gen[k] >= dur_pkts:
                        active.discard(k)
                        break
                    c = sources[k].chunk(CHUNK if dur_pkts is None else min(CHUNK, dur_pkts - gen[k]))
                    if c is None:
                        active.discard(k)
                        break
                    p, rel, ngen, ndrop = c
                    gen[k] += ngen
                    stats[k]["dropped"] += ndrop
                    pend[k] = [p, rel, 0]
                    continue
                p, rel, j = pend[k]
                j2 = int(np.searchsorted(rel, now, side="right"))
                if j2 > j:
                    lag = (now - rel[j]) / a.speed  # how far behind schedule the sender is (bursts on a busy host)
                    if lag > max_lag[0]:
                        max_lag[0] = lag
                    sk, dst = socks[k], dest[k]
                    for i in range(j, j2):
                        sk.sendto(p[i], dst)
                    note(k, p[j:j2])
                    pend[k][2] = j2
                if j2 < len(p):
                    nxt = min(nxt, rel[j2])
                    break
        if nxt < float("inf"):
            dt = (nxt - now) / a.speed
            if dt > 0:
                time.sleep(min(dt, 0.002))
    el = time.monotonic() - t0
    tot = sum(s["sent"] for s in stats.values())
    log(f"sent {tot} packets in {el:.1f} s ({tot / max(el, 1e-9) / max(len(stats), 1):.0f} packets/s per array), "
        f"max sender lag {1000 * max_lag[0]:.1f} ms (packets sent as a burst when > ~10 ms)")
    summary()
    for s in socks.values():
        s.close()


if __name__ == "__main__":
    main()
