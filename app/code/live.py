"""LIVE detector: receive the arrays' UDP packets, keep a ring buffer per array, and every hop
(default 0.5 s) score the latest 2 s window exactly like infer.py does on recordings.
One JSON line per update on stdout (same keys as infer.py where possible).

Packet (1040 B, see skyear/pkt.py): EB 90 55 CC | uint32 LE counter | EB 90 3F 01 00 00 00 00 |
512 x int16 LE = 4 samples x 128 mics, time-major. 4000 packets/s per array = 16 kHz.

Array identification (the destination port is not known in advance):
  one shared port, array by source IP (default IPs are the real ones):
    python live.py --model M1 M2 M3 --port 5000 --ips A8=192.168.0.8,B2=192.168.0.2,C9=192.168.0.9
  one port per array (source IP ignored):
    python live.py --model M1 --ports A8=5001,B2=5002,C9=5003
Only the arrays in the mapping are expected; fewer live arrays -> DEGRADED, none -> BLIND.

States (infer.py's per-window rules + live-only checks):
  array not alive (BLIND, excluded from fusion): no packets for > 1 s, ring still filling, > 20 % zero-filled
      samples in the window (infer.py rule), >= --max_dead_mics stuck mics or >= 4 of the 8 input mics stuck
  global BLIND: no alive array, or every alive array clipping (> 1 % of samples at full scale); alarm forced
      off and the M-of-N history cleared (as infer.py)
  global DEGRADED: any array clipping, wind index > 12 dB, an expected array not alive, packet loss > 5 %
      (rolling 2 s), a stuck mic among the 8 model-input mics
t_s = window start, t_avail_s = window end (s since live.py started), as in infer.py.
--random_model: tiny randomly initialised DroneNet, FOR TESTING ONLY, NOT FOR DEPLOYMENT.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import signal
import socket
import sys
import threading
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer import MICS, wind_index  # noqa: E402  (same channel choice / wind index as offline)
from skyear.harmonic import extract_combs, group_combs  # noqa: E402
from skyear.model import DroneNet  # noqa: E402
from skyear.pkt import FS, HDR_BYTES, N_MIC, PKT_BYTES, PKT_PER_S, SAMPLES_PER_PKT  # noqa: E402

ARRAYS = ("A8", "B2", "C9")
DEFAULT_IPS = "A8=192.168.0.8,B2=192.168.0.2,C9=192.168.0.9"
SLOT = 2048  # receive slot > PKT_BYTES so oversize datagrams are detected, not silently truncated
U32 = 1 << 32


def log(*a):
    print("[live]", *a, file=sys.stderr, flush=True)


def parse_map(s: str | None) -> dict[str, str]:
    """'A8=5001,B2=5002' -> {'A8': '5001', 'B2': '5002'}"""
    out = {}
    for part in (s or "").split(","):
        part = part.strip()
        if part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def build_window(raw: np.ndarray) -> np.ndarray:
    """int16 [T, 128] -> float32 [9, T]: ch0 = mean of all 128 mics, ch1..8 = MICS (= infer.load_array)."""
    s = raw.astype(np.float32).mean(1, keepdims=True)
    return np.concatenate([s, raw[:, MICS].astype(np.float32)], 1).T


# ----------------------------------------------------------------------------------------------- ingest
class ArrayState:
    """Per-array packet decoder (counter tracking, zero-fill, resync) + int16 ring buffer [cap, 128]."""

    def __init__(self, name: str, ring_s: float = 10.0, max_fill_pkts: int = PKT_PER_S, late_pkts: int = 64):
        self.name = name
        self.cap = int(ring_s * FS)
        self.ring = np.zeros((self.cap, N_MIC), np.int16)
        self.head = 0  # total samples ever written (monotonic)
        self.lock = threading.Lock()
        self.max_fill = max_fill_pkts  # counter jumps up to this many missing packets are zero-filled
        self.late = late_pkts  # counter steps back by <= this: late/reordered packet, dropped
        self.last_seq: int | None = None
        self.last_rx: float | None = None  # time.monotonic() of the newest packet
        self.first_rx: float | None = None
        self.src = None
        self.rx = 0  # packets accepted
        self.missing = 0  # packets zero-filled (counter gaps)
        self.bad_sync = 0
        self.bad_len = 0
        self.dup = 0
        self.late_n = 0
        self.resyncs = 0

    # -- decoding
    def ingest(self, p: np.ndarray, now: float, src=None) -> None:
        """p: uint8 [n, PKT_BYTES] raw packets of this array, in arrival order."""
        ok = (p[:, 0] == 0xEB) & (p[:, 1] == 0x90) & (p[:, 2] == 0x55) & (p[:, 3] == 0xCC)
        nbad = int((~ok).sum())
        if nbad:
            p = p[ok]
        n = len(p)
        if n == 0:
            with self.lock:
                self.bad_sync += nbad
            return
        seq = np.ascontiguousarray(p[:, 4:8]).view("<u4")[:, 0].astype(np.int64)
        data = np.ascontiguousarray(p[:, HDR_BYTES:PKT_BYTES]).view("<i2").reshape(n, SAMPLES_PER_PKT, N_MIC)
        prev = self.last_seq
        d = np.diff(seq, prepend=(seq[0] - 1) if prev is None else prev) % U32
        if bool(((d >= 1) & (d <= self.max_fill + 1)).all()):  # fast path: in order, gaps fillable
            pos = np.cumsum(d) - 1
            total = int(pos[-1]) + 1
            if total == n:
                out = data.reshape(-1, N_MIC)
            else:
                out = np.zeros((total, SAMPLES_PER_PKT, N_MIC), np.int16)
                out[pos] = data
                out = out.reshape(-1, N_MIC)
            missing, dup, late, resync = total - n, 0, 0, 0
        else:  # slow path: duplicates, reordering, restarts
            chunks, missing, dup, late, resync = [], 0, 0, 0, 0
            last = prev
            for i in range(n):
                s = int(seq[i])
                di = 1 if last is None else (s - last) % U32
                if di == 0:
                    dup += 1
                    continue
                if di >= U32 - self.late:
                    late += 1
                    continue
                if di > self.max_fill + 1:  # big jump / device restart: resync, do not fill
                    resync += 1
                    di = 1
                if di > 1:
                    chunks.append(np.zeros(((di - 1) * SAMPLES_PER_PKT, N_MIC), np.int16))
                    missing += di - 1
                chunks.append(data[i])
                last = s
            out = np.concatenate(chunks) if chunks else np.zeros((0, N_MIC), np.int16)
            seq = np.array([last if last is not None else -1])
        with self.lock:
            self._write(out)
            self.last_seq = int(seq[-1]) if seq[-1] >= 0 else self.last_seq
            self.rx += n - dup - late
            self.missing += missing
            self.dup += dup
            self.late_n += late
            self.resyncs += resync
            self.bad_sync += nbad
            self.last_rx = now
            if self.first_rx is None:
                self.first_rx = now
            if src is not None:
                self.src = src

    def _write(self, x: np.ndarray) -> None:
        n = len(x)
        if n == 0:
            return
        if n >= self.cap:
            x, self.head = x[-self.cap:], self.head + n - self.cap
            n = self.cap
        i = self.head % self.cap
        k = min(n, self.cap - i)
        self.ring[i:i + k] = x[:k]
        if k < n:
            self.ring[:n - k] = x[k:]
        self.head += n

    # -- reading
    def latest(self, n: int):
        """Copy of the newest n samples [n, 128] int16, or None if fewer were received."""
        if n > self.cap:
            raise ValueError(f"window {n} > ring {self.cap} samples: increase --ring_s")
        with self.lock:
            if self.head < n:
                return None
            i = (self.head - n) % self.cap
            if i + n <= self.cap:
                return self.ring[i:i + n].copy()
            return np.concatenate([self.ring[i:], self.ring[:n - (self.cap - i)]])

    def snapshot(self) -> dict:
        with self.lock:
            return dict(head=self.head, last_rx=self.last_rx, first_rx=self.first_rx, rx=self.rx,
                        missing=self.missing, bad_sync=self.bad_sync, bad_len=self.bad_len, dup=self.dup,
                        late=self.late_n, resyncs=self.resyncs, last_seq=self.last_seq,
                        src=None if self.src is None else f"{self.src[0]}:{self.src[1]}")


def open_socket(port: int, bind: str = "0.0.0.0", rcvbuf: int = 32 << 20) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    forced = False
    force_opt = getattr(socket, "SO_RCVBUFFORCE", 33 if sys.platform.startswith("linux") else None)
    if force_opt is not None:  # works as root / CAP_NET_ADMIN, ignores net.core.rmem_max
        try:
            s.setsockopt(socket.SOL_SOCKET, force_opt, rcvbuf)
            forced = True
        except OSError:
            pass
    if not forced:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
    got = s.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)  # Linux reports 2x the usable size
    if got < rcvbuf:
        log(f"port {port}: SO_RCVBUF is {got} B < requested {rcvbuf} B (capped by net.core.rmem_max). "
            f"Raise it to avoid kernel drops: sudo sysctl -w net.core.rmem_max={rcvbuf}")
    s.bind((bind, port))
    s.setblocking(False)
    return s


class RawPacketWriter:
    """Thread-safe raw .pkt recorder matching record_live.py format ([float64 ts][1040B pkt])."""

    def __init__(self, out_dir: str, names: list[str]):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self._lock = threading.Lock()
        self._files = {n: open(os.path.join(out_dir, f"{n}.pkt"), "wb") for n in names}
        self.counts = {n: 0 for n in names}
        self.t0 = time.strftime("%Y-%m-%d %I:%M:%S %p")

    def write_batch(self, name: str, pkts: np.ndarray) -> None:
        f = self._files.get(name)
        if f is None or len(pkts) == 0:
            return
        t = time.perf_counter()
        # Vectorised record packing: [float64 ts][1040B uint8]
        n = len(pkts)
        rec = np.empty(n, dtype=[("t", "<f8"), ("p", "u1", PKT_BYTES)])
        rec["t"] = t
        rec["p"] = pkts
        with self._lock:
            if not f.closed:
                f.write(rec.tobytes())
                self.counts[name] += n

    def close(self) -> None:
        with self._lock:
            for f in self._files.values():
                if not f.closed:
                    f.close()
        meta = dict(
            recorded_at=self.t0,
            finished_at=time.strftime("%Y-%m-%d %I:%M:%S %p"),
            packets=dict(self.counts),
            notes="raw UDP session packets captured live by SkyEar360",
        )
        try:
            json.dump(meta, open(os.path.join(self.out_dir, "meta.json"), "w"), indent=1)
        except Exception:
            pass


class Receiver(threading.Thread):
    """Drains one UDP socket in batches; routes each packet to an ArrayState by port (fixed) or source IP."""

    def __init__(self, sock: socket.socket, fixed: ArrayState | None = None, by_ip: dict | None = None,
                 stop: threading.Event | None = None, batch: int = 256, poll_s: float = 0.004,
                 raw_writer: RawPacketWriter | None = None):
        super().__init__(daemon=True, name=f"rx-{sock.getsockname()[1]}")
        self.sock, self.fixed, self.by_ip = sock, fixed, by_ip or {}
        self.stop = stop or threading.Event()
        self.batch, self.poll_s = batch, poll_s
        self.raw_writer = raw_writer
        self.unknown: dict[str, int] = collections.Counter()
        self.error: BaseException | None = None

    def run(self):
        try:
            self._run()
        except BaseException as e:  # noqa: BLE001  report, do not die silently
            self.error = e
            log(f"receiver {self.name} crashed: {e!r}")

    def _run(self):
        buf = np.zeros((self.batch, SLOT), np.uint8)
        views = [memoryview(buf[i]) for i in range(self.batch)]
        lens = np.zeros(self.batch, np.int64)
        srcs: list = [None] * self.batch
        sock = self.sock
        while not self.stop.is_set():
            n = 0
            while n < self.batch:
                try:
                    nb, addr = sock.recvfrom_into(views[n], SLOT)
                except (BlockingIOError, InterruptedError):
                    break
                except OSError:
                    if self.stop.is_set():
                        return
                    raise
                lens[n], srcs[n] = nb, addr
                n += 1
            if n:
                self._dispatch(buf[:n], lens[:n], srcs[:n], time.monotonic())
            if n < self.batch:
                time.sleep(self.poll_s)  # let packets accumulate (kernel buffers them): bigger, cheaper batches

    def _dispatch(self, buf, lens, srcs, now):
        good = lens == PKT_BYTES
        if self.fixed is not None:
            st = self.fixed
            if not good.all():
                with st.lock:
                    st.bad_len += int((~good).sum())
            if good.any():
                pkts = buf[good, :PKT_BYTES]
                if self.raw_writer is not None:
                    self.raw_writer.write_batch(st.name, pkts)
                st.ingest(pkts, now, srcs[int(np.argmax(good))])
            return
        groups: dict[ArrayState, list[int]] = {}
        for i, addr in enumerate(srcs):
            st = self.by_ip.get(addr[0])
            if st is None:
                ip = addr[0]
                if self.unknown[ip] == 0:
                    log(f"packets from unknown source {ip}:{addr[1]} on port {self.sock.getsockname()[1]} "
                        f"(len {int(lens[i])}) ignored: add it to --ips, e.g. --ips A8={ip}")
                self.unknown[ip] += 1
                continue
            if not good[i]:
                with st.lock:
                    st.bad_len += 1
                continue
            groups.setdefault(st, []).append(i)
        for st, idx in groups.items():
            pkts = buf[idx, :PKT_BYTES]
            if self.raw_writer is not None:
                self.raw_writer.write_batch(st.name, pkts)
            st.ingest(pkts, now, srcs[idx[-1]])


def setup_ingest(a, stop: threading.Event, raw_writer: RawPacketWriter | None = None):
    """Return ({name: ArrayState}, [Receiver]) from --port/--ports/--ips."""
    arrays, receivers = {}, []
    kw = dict(ring_s=a.ring_s, max_fill_pkts=a.max_fill_pkts)
    if a.ports:
        for name, port in parse_map(a.ports).items():
            arrays[name] = ArrayState(name, **kw)
            receivers.append(Receiver(open_socket(int(port), a.bind, a.rcvbuf), fixed=arrays[name],
                                      stop=stop, raw_writer=raw_writer))
    else:
        by_ip = {}
        for name, ip in parse_map(a.ips).items():
            arrays[name] = ArrayState(name, **kw)
            by_ip[ip] = arrays[name]
        receivers.append(Receiver(open_socket(a.port, a.bind, a.rcvbuf), by_ip=by_ip,
                                  stop=stop, raw_writer=raw_writer))
    return arrays, receivers


# ----------------------------------------------------------------------------------------------- scoring
def load_models(a, dev):
    """CNN checkpoints (as infer.py) or, for tests only, a random tiny DroneNet; plus optional tree."""
    models = []
    if a.random_model:
        from skyear.features import WIDE
        log("WARNING: --random_model = randomly initialised DroneNet. TESTING ONLY, NOT FOR DEPLOYMENT.")
        torch.manual_seed(0)
        models.append(DroneNet(feat_kw=dict(WIDE), width=a.random_width).to(dev).eval())
    for path in a.model or []:
        ck = torch.load(path, map_location=dev)
        m = DroneNet(feat_kw=ck.get("feat_kw"), width=ck.get("width", 32)).to(dev).eval()
        m.load_state_dict(ck["model"])
        models.append(m)
    if not models:
        raise SystemExit("need --model CKPT [CKPT ...] (or --random_model for testing)")
    tree = None
    if a.tree:
        import pickle

        from skyear.features import FeatureExtractor
        from tree_head import TreeModel
        tk = pickle.load(open(a.tree, "rb"))
        tree = TreeModel(tk["clf"], FeatureExtractor(**tk.get("feat_kw", {})).to(dev), tk.get("bands"))
    return models, tree


def cnn_from_feats(m: DroneNet, feats: torch.Tensor, harm: torch.Tensor) -> torch.Tensor:
    """DroneNet.forward after its feature extractor (kept line-for-line identical to skyear/model.py)."""
    s = m.spec(feats).mean(-1)
    s = torch.cat([s.mean(-1), s.amax(-1)], 1)
    h = m.harm(harm.unsqueeze(1)).mean(-1)
    h = torch.cat([h.mean(-1), h.amax(-1)], 1)
    return m.head(torch.cat([s, h], 1)).squeeze(1)


def pick_device(want: str | None) -> str:
    """cuda if requested/available AND usable (a busy or broken GPU falls back to CPU), else cpu."""
    if want == "cpu" or (want is None and not torch.cuda.is_available()):
        return "cpu"
    try:
        (torch.zeros(1, device="cuda") + 1).item()
        return "cuda"
    except Exception as e:  # noqa: BLE001
        log(f"WARNING: CUDA not usable ({str(e).splitlines()[0]}), falling back to CPU")
        return "cpu"


class Detector:
    """infer.py's per-window logic, for a dict of live windows (arrays absent / BLIND -> None)."""

    def __init__(self, models, tree, thr, dev, names, m=3, n=5, wind_degraded_db=12.0, f0_consensus=0,
                 loss_degraded_pct=5.0, clip_frac=0.01, max_dead_mics=64, win_s=2.0):
        self.models, self.tree, self.thr, self.dev, self.names = models, tree, thr, dev, list(names)
        self.fe = models[0].fe
        self.m, self.n, self.win_s = m, n, win_s
        self.wind_db, self.f0_consensus = wind_degraded_db, f0_consensus
        self.loss_pct, self.clip_frac, self.max_dead = loss_degraded_pct, clip_frac, max_dead_mics
        self.hist: collections.deque = collections.deque(maxlen=n)
        self.alarm_prev = False
        self.fused_all: list[float] = []
        self.f0_grid = self.fe.f0_grid.cpu().numpy()
        self.shared_fe = all(m.fe.kw == self.fe.kw for m in models)
        self.fusion = "mean"     # mean | max (max = any single array can raise the alarm: most sensitive)
        self.site_delta = None   # name -> tensor [3, F]: (training reference - this site) feature profile
        self.collect = None      # calibration: list of (keys, alive, fx[:, :3] half on cpu)
        self.cur_alive = None
        self.nov_base = None     # name -> (mu, sd) tensors [F0]: site baseline of the harmonic-comb evidence
        self.nov_thr = None
        self.last_nov = None     # (z per scored array, f0 of the novel comb per array)
        # display only: whitened beam spectrum on 160 log-spaced bands (max inside each band keeps rotor lines)
        lo, hi = self.fe.b0 * self.fe.bin_hz, (self.fe.b1 - 1) * self.fe.bin_hz
        e = np.unique(np.clip(np.round(np.geomspace(lo, hi, 161) / self.fe.bin_hz).astype(int) - self.fe.b0,
                              0, self.fe.n_bins - 1))
        self.spec_edges, self.spec_range = e, (round(float(lo), 1), round(float(hi), 1))

    def set_site_norm(self, delta: dict):
        F_ = self.fe.n_bins
        bad = [k for k, v in delta.items() if len(v[0]) != F_]
        if bad:
            raise SystemExit(f"ERROR: site_norm profile has wrong bin count for {bad} (model has {F_} bins): recalibrate")
        if not self.shared_fe:
            raise SystemExit("ERROR: --site_norm needs ensemble members with identical feature settings")
        self.site_delta = {k: torch.tensor(np.array(v), dtype=torch.float32, device=self.dev) for k, v in delta.items()}

    def _apply_norm(self, fx, keys, delta=None):
        delta = delta if delta is not None else self.site_delta
        z = torch.zeros(3, fx.shape[2], device=fx.device)
        d = torch.stack([delta.get(k, z) for k in keys])
        fx = fx.clone()
        fx[:, :3] += d[..., None]
        fx[:, 2].clamp_(0, 1)
        return fx, self.fe.harmonic(fx[:, 0] * 10)

    def set_novelty(self, base: dict, thr):
        nf = len(self.fe.f0_grid)
        for k, v in base.items():
            if len(v["mu"]) != nf:
                raise SystemExit(f"ERROR: novelty baseline for {k} has {len(v['mu'])} f0 bins, model has {nf}: recalibrate")
        self.nov_base = {k: (torch.tensor(v["mu"], device=self.dev), torch.tensor(v["sd"], device=self.dev))
                         for k, v in base.items()}
        self.nov_thr = thr

    def fuse(self, logit, am):
        return float(np.max(logit[am]) if self.fusion == "max" else np.mean(logit[am]))

    @torch.no_grad()
    def score(self, xs: list[np.ndarray], keys: list | None = None):
        X = torch.from_numpy(np.stack(xs)).float().to(self.dev)
        fx, hx = self.fe(X)
        hm = hx.mean(-1)  # [B, F0] raw comb evidence (before site normalisation) for the novelty detector
        if self.collect is not None and keys is not None and len(self.collect) < 600:
            self.collect.append((list(keys), list(self.cur_alive or [True] * len(keys)), fx[:, :3].half().cpu(),
                                 hm.cpu()))
        self.last_nov = None
        if self.nov_base is not None and keys is not None:
            zs, fs = [], []
            for i, k in enumerate(keys):
                if k in self.nov_base:
                    mu, sd = self.nov_base[k]
                    z = (hm[i] - mu) / (sd + NOV_EPS)
                    j = int(z.argmax())
                    zs.append(float(z[j]))
                    fs.append(float(self.fe.f0_grid[j]))
                else:
                    zs.append(float("nan"))
                    fs.append(float("nan"))
            self.last_nov = (np.array(zs), np.array(fs))
        if self.site_delta is not None and keys is not None:
            fx, hx = self._apply_norm(fx, keys)
        if self.shared_fe:  # same features for every member: compute the STFT features once (~40 % faster on CPU)
            lt = torch.stack([cnn_from_feats(m, fx, hx) for m in self.models]).mean(0)
        else:
            lt = torch.stack([m(X) for m in self.models]).mean(0)
        if self.tree is not None:
            lt = (lt + self.tree(X)) / 2
        W = fx[:, 0].mean(-1).cpu().numpy() * 10
        f0 = self.fe.f0_grid[hx.mean(-1).argmax(-1)].cpu().numpy()
        return lt.cpu().numpy(), W, f0

    def array_health(self, raw: np.ndarray, x9: np.ndarray, loss: float | None):
        """Window QC for one array that delivered a full window -> (alive, clipping, reasons, info).
        alive / clipping use exactly infer.py's per-window rules on the 8 raw mic channels; dead mics and
        packet loss are live-only additions."""
        zero_frac = float((x9[1:] == 0).mean())
        clip = float((np.abs(x9[1:]) >= 32767).mean())
        dead_m = raw[-PKT_PER_S * SAMPLES_PER_PKT // 2:].std(0) < 1  # stuck mics over the last 0.5 s (cheap)
        dead, dead_in = int(dead_m.sum()), int(dead_m[MICS].sum())
        info = dict(dead_mics=dead, dead_input_mics=dead_in, clip_frac=round(clip, 5), zero_frac=round(zero_frac, 4))
        reasons = []
        alive = zero_frac < 0.2  # infer.py: zero-filled gaps are missing data -> >20 % zeros = not alive
        if not alive:
            reasons.append("gaps_or_silent")
        if dead >= self.max_dead or dead_in >= len(MICS) // 2:
            alive = False
            reasons.append("dead_mics")
        elif dead_in:
            reasons.append("dead_mic_in_input")
        clipping = clip > self.clip_frac
        if clipping:
            reasons.append("clipping")
        if loss is not None and loss > self.loss_pct:
            reasons.append("packet_loss")
        return alive, clipping, reasons, info

    def step(self, t_s: float, raws: dict, why: dict, loss: dict) -> dict:
        """raws: name -> int16 [win, 128] or None; why: name -> reason if None; loss: name -> pct.
        Arrays with a full window are all scored (per_array logit, as infer.py); only alive ones are fused."""
        x9s, alive, clipw, per_state, reasons, ainfo = {}, {}, {}, {}, [], {}
        for k in self.names:
            raw = raws.get(k)
            if raw is None:
                per_state[k], ainfo[k] = "BLIND", {}
                reasons.append(f"{k}:{why.get(k, 'no_packets')}")
                continue
            x9s[k] = build_window(raw)
            alive[k], clipw[k], rs, ainfo[k] = self.array_health(raw, x9s[k], loss.get(k))
            per_state[k] = "BLIND" if not alive[k] else ("DEGRADED" if rs else "OK")
            reasons += [f"{k}:{r}" for r in rs]
        scored = list(x9s)
        live = [k for k in scored if alive[k]]
        per_array = {k: None for k in self.names}
        f0_per = {k: None for k in self.names}
        fused, wi = float("nan"), None
        spec = None
        nov, nov_per, nov_f0 = None, {k: None for k in self.names}, {k: None for k in self.names}
        W = f0_arr = None
        if scored:
            self.cur_alive = [alive[k] for k in scored]
            logit, W, f0_arr = self.score([x9s[k] for k in scored], scored)
            am = np.array([alive[k] for k in scored])
            for i, k in enumerate(scored):
                per_array[k] = round(float(logit[i]), 3)
                f0_per[k] = round(float(f0_arr[i]), 1)
            if self.last_nov is not None:
                nz, nf0 = self.last_nov
                for i, k in enumerate(scored):
                    if nz[i] == nz[i]:
                        nov_per[k] = round(float(nz[i]), 2)
                        nov_f0[k] = round(float(nf0[i]), 1)
                okz = [nz[i] for i, k in enumerate(scored) if alive[k] and nz[i] == nz[i]]
                if okz:
                    nov = float(max(okz))
            wind = {k: wind_index(x9s[k]) for k in scored}
            wi = max(wind.values())
            for k in live:
                if wind[k] > self.wind_db:
                    reasons.append(f"{k}:wind")
                    per_state[k] = "DEGRADED"
            if am.any():
                fused = self.fuse(logit, am)
                self.fused_all.append(fused)
            W, f0_arr = W[am], f0_arr[am]
            if len(W):
                Wm_ = W.mean(0)
                e = self.spec_edges
                spec = [round(float(Wm_[e[i]:max(e[i + 1], e[i] + 1)].max()), 1) for i in range(len(e) - 1)]
        agree = True
        if self.f0_consensus and f0_arr is not None and len(f0_arr) >= 2:
            agree = False
            for i in range(len(f0_arr)):
                for j in range(i + 1, len(f0_arr)):
                    r = f0_arr[i] / f0_arr[j]
                    if any(abs(r / mm - 1) < 0.04 for mm in (0.5, 1.0, 2.0)):
                        agree = True
        nov_hit = bool(nov is not None and self.nov_thr is not None and nov > self.nov_thr)
        self.hist.append(bool((fused > self.thr and agree) or nov_hit))
        alarm = sum(self.hist) >= self.m
        # global state = infer.py's rules (+ live-only: packet loss, dead mics, arrays without packets)
        if not live or all(clipw[k] for k in live):
            state = "BLIND"
        elif any(clipw.values()) or (wi is not None and wi > self.wind_db) or len(live) < len(self.names) \
                or any(per_state[k] != "OK" for k in live):
            state = "DEGRADED"
            if len(live) < len(self.names):
                reasons.append("not_all_arrays_alive")
        else:
            state = "OK"
        if state == "BLIND":  # infer.py / CONTEXT.md 12: never alarm while blind; clear the vote history
            alarm = False
            self.hist.clear()
        drones = []
        if alarm:
            drones = group_combs(extract_combs(W.mean(0), self.f0_grid, self.fe.bin_hz, self.fe.b0))
        msg = dict(t_s=round(t_s - self.win_s, 2), t_avail_s=round(t_s, 2),
                   prob=round(float(1 / (1 + np.exp(-fused))), 4) if fused == fused else None,
                   per_array=per_array, alarm=bool(alarm), alarm_onset=bool(alarm and not self.alarm_prev),
                   drone_count=len(drones) if alarm else 0,
                   drones=[dict(f0_hz=[round(c["f0"], 1) for c in d["combs"]], score_db=round(d["score_db"], 1))
                           for d in drones],
                   state=state, wind_index_db=round(wi, 1) if wi is not None else None,
                   f0_per_array=f0_per, f0_agree=bool(agree),
                   fused_logit=round(fused, 3) if fused == fused else None, thr_logit=self.thr,
                   arrays_alive=live, per_array_state=per_state, reasons=reasons, array_qc=ainfo,
                   fusion=self.fusion, site_norm=self.site_delta is not None,
                   novelty=round(nov, 2) if nov is not None else None, novelty_per_array=nov_per,
                   novelty_f0=nov_f0, novelty_thr=self.nov_thr, novelty_hit=nov_hit,
                   spec=spec, spec_range=self.spec_range)
        self.alarm_prev = alarm
        return msg


# ----------------------------------------------------------------------------------------------- site normalisation
NOV_EPS = 0.3  # dB: floor on the baseline sd (a perfectly steady bin must not make any change look infinite)


@torch.no_grad()
def ref_profile(det: Detector, session: str, names) -> dict:
    """Mean [3, F] feature profile (whitened beam, whitened mics, coherence) of a TRAINING background recording,
    per array (an array missing in the session gets the mean of the others)."""
    from skyear.pkt import read_pkt
    out = {}
    win = int(det.win_s * FS)
    for k in names:
        p = os.path.join(session, f"{k}.pkt")
        if not os.path.exists(p):
            continue
        raw, _ = read_pkt(p)
        x = build_window(raw)
        ws = np.stack([x[:, s:s + win] for s in range(0, x.shape[1] - win + 1, win // 2)])
        acc = []
        for i in range(0, len(ws), 8):
            fx, _ = det.fe(torch.from_numpy(ws[i:i + 8]).float().to(det.dev))
            acc.append(fx[:, :3].mean(-1))
        out[k] = torch.cat(acc).mean(0)
    if not out:
        raise SystemExit(f"ERROR: reference session {session} has no array .pkt files")
    mean = torch.stack(list(out.values())).mean(0)
    return {k: out.get(k, mean) for k in names}


@torch.no_grad()
def finish_calibration(det: Detector, ref: dict, names) -> dict:
    """From the collected background windows: site profile per array -> delta = ref - site, then the 99.5th pct
    of the NORMALISED fused logit (mean and max fusion) = threshold."""
    acc = {k: [] for k in names}
    for keys, alive, fx, _ in det.collect:
        for i, k in enumerate(keys):
            if alive[i]:
                acc[k].append(fx[i].float().mean(-1))
    delta = {}
    for k in names:
        if acc[k]:
            delta[k] = (ref[k] - torch.stack(acc[k]).mean(0).to(det.dev))
    if not delta:
        return {}
    fm, fx_max = [], []
    for keys, alive, fx, _ in det.collect:
        f = fx.float().to(det.dev)
        full = torch.zeros(f.shape[0], 4, f.shape[2], f.shape[3], device=det.dev)  # level ch. unused (use_level=False)
        full[:, :3] = f
        nf, hx = det._apply_norm(full, keys, delta)
        lt = torch.stack([cnn_from_feats(m, nf, hx) for m in det.models]).mean(0).cpu().numpy()
        am = np.array(alive)
        if am.any():
            fm.append(float(np.mean(lt[am])))
            fx_max.append(float(np.max(lt[am])))
    q = lambda v: float(np.quantile(np.array(v), 0.995)) if v else None  # noqa: E731
    # novelty baseline: per array mean/sd of the comb evidence per f0. Threshold honestly out-of-sample: baseline
    # from one half of the calibration, novelty scored on the other half (both ways), 99.5th pct of max over arrays
    hs = {k: [] for k in names}
    for wi_, (keys, alive, _, hm) in enumerate(det.collect):
        for i, k in enumerate(keys):
            if alive[i]:
                hs[k].append((wi_, hm[i]))
    base, zmax = {}, {}
    nW = len(det.collect)
    for k, lst in hs.items():
        if len(lst) < 8:
            continue
        idx = np.array([w for w, _ in lst])
        H = torch.stack([h for _, h in lst]).float()
        base[k] = dict(mu=H.mean(0).numpy().round(4).tolist(), sd=H.std(0).numpy().round(4).tolist())
        half = idx < nW // 2
        for a_, b_ in ((half, ~half), (~half, half)):
            if a_.sum() < 4 or b_.sum() < 1:
                continue
            mu, sd = H[a_].mean(0), H[a_].std(0)
            z = ((H[b_] - mu) / (sd + NOV_EPS)).max(1).values.numpy()
            for w, v in zip(idx[b_], z):
                zmax[w] = max(zmax.get(w, -1e9), float(v))
    zv = np.array(list(zmax.values()))
    nov = dict(novelty_base=base, novelty_thr=q(list(zv)),
               novelty_bg_quantiles=({f"p{int(p_ * 100)}": round(float(np.quantile(zv, p_)), 2)
                                      for p_ in (0.5, 0.9, 0.99, 1.0)} if len(zv) else None)) if base else {}
    return dict(**nov, site_delta={k: v.cpu().numpy().round(4).tolist() for k, v in delta.items()},
                thr_logit_mean=q(fm), thr_logit_max=q(fx_max), n_windows=len(fm),
                bg_logit_max_max=float(np.max(fx_max)) if fx_max else None,
                bg_prob_median_max=float(1 / (1 + np.exp(-np.median(fx_max)))) if fx_max else None)


# ----------------------------------------------------------------------------------------------- main
def write_clip(path: str, raw: np.ndarray) -> None:
    """Beam (mean of the 128 mics) of raw int16 [n, 128] -> peak-normalised 16-bit mono WAV, written atomically
    (display / external-check only: the detector never reads it)."""
    import wave
    x = raw.astype(np.float32).mean(1)
    x -= x.mean()
    pk = float(np.abs(x).max()) or 1.0
    y = np.clip(x / pk * 0.9 * 32767, -32768, 32767).astype("<i2")
    tmp = path + ".tmp"
    with wave.open(tmp, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(FS)
        w.writeframes(y.tobytes())
    os.replace(tmp, path)


class LossMeter:
    """Rolling packet loss % over the last `win_s` seconds from cumulative (rx, missing) counters."""

    def __init__(self, win_s: float = 2.0):
        self.win_s = win_s
        self.h: collections.deque = collections.deque()

    def update(self, now: float, rx: int, missing: int) -> float | None:
        self.h.append((now, rx, missing))
        while len(self.h) > 2 and now - self.h[1][0] >= self.win_s:
            self.h.popleft()
        _, rx0, m0 = self.h[0]
        drx, dm = rx - rx0, missing - m0
        if len(self.h) == 1:  # first call: cumulative
            drx, dm = rx, missing
        tot = drx + dm
        return round(100.0 * dm / tot, 2) if tot > 0 else None


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", default=None, help="checkpoints (ensemble = mean logit)")
    ap.add_argument("--tree", default=None, help="optional tree.pkl; logit = mean(CNN ensemble, trees)")
    ap.add_argument("--thr", type=float, default=None, help="fused-logit threshold (overrides --thr_file)")
    ap.add_argument("--thr_file", default=None, help="site calibration json with thr_logit (infer.py --calibrate)")
    ap.add_argument("--random_model", action="store_true",
                    help="TESTING ONLY, NOT FOR DEPLOYMENT: random tiny DroneNet instead of a checkpoint")
    ap.add_argument("--random_width", type=int, default=8)
    ap.add_argument("--port", type=int, default=5000, help="shared UDP port (arrays told apart by --ips)")
    ap.add_argument("--handshake", action="store_true",
                    help="real arrays: send the start packet + 40 ms heartbeat to each --ips array (control port "
                         "8081) so it streams to --port (use --port 8088); see array_link.py")
    ap.add_argument("--ports", default=None, help="one port per array, e.g. A8=5001,B2=5002,C9=5003")
    ap.add_argument("--ips", default=DEFAULT_IPS, help="array by source IP on the shared port")
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--rcvbuf", type=int, default=32 << 20)
    ap.add_argument("--ring_s", type=float, default=10.0)
    ap.add_argument("--max_fill_pkts", type=int, default=PKT_PER_S,
                    help="counter gaps up to this many packets are zero-filled; bigger jumps resync")
    ap.add_argument("--win_s", type=float, default=2.0)
    ap.add_argument("--hop_s", type=float, default=0.5)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--wind_degraded_db", type=float, default=12.0)
    ap.add_argument("--loss_degraded_pct", type=float, default=5.0)
    ap.add_argument("--loss_win_s", type=float, default=2.0, help="window for the rolling packet loss %%")
    ap.add_argument("--stale_s", type=float, default=1.0, help="array BLIND if no packet for this long")
    ap.add_argument("--clip_frac", type=float, default=0.01)
    ap.add_argument("--max_dead_mics", type=int, default=64,
                    help="array not alive if this many of 128 mics are stuck (or >= 4 of the 8 model-input mics)")
    ap.add_argument("--f0_consensus", type=int, default=0,
                    help="hardened mode: a window counts only if >=2 live arrays agree on the rotor f0")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--threads", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 2)),
                    help="torch CPU threads (default leaves 2 cores for the receivers)")
    ap.add_argument("--log", default=None, help="also append the JSON lines to this file")
    ap.add_argument("--clip_dir", default=None,
                    help="every --clip_every s write <array>.wav (last --clip_s s of the 128-mic beam) here")
    ap.add_argument("--clip_every", type=float, default=5.0)
    ap.add_argument("--clip_s", type=float, default=4.0)
    ap.add_argument("--raw_dir", default=None, help="also record raw UDP .pkt files per array into this directory")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0 = run forever)")
    ap.add_argument("--calibrate", default=None,
                    help="on exit write site threshold json (99.5th pct of fused logits): run on BACKGROUND only")
    ap.add_argument("--fusion", default="mean", choices=["mean", "max"],
                    help="combine arrays: mean logit, or max = ANY array can alarm (most sensitive)")
    ap.add_argument("--site_norm", default=None,
                    help="calibration json with site_delta (from --calibrate): maps this site's steady background "
                         "(hum, vibration, mic/array gain) onto the training reference before the model")
    ap.add_argument("--novelty_thr", type=float, default=None,
                    help="override the novelty (new harmonic comb vs site baseline) threshold from --site_norm")
    ap.add_argument("--no_novelty", action="store_true", help="disable the novelty detector")
    ap.add_argument("--ref_session", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                         "samples", "0004_bg_Outdoor_181010_20s"),
                    help="training background recording used as the normalisation reference (calibration)")
    ap.add_argument("--status_s", type=float, default=10.0, help="stderr packet status every N s (0 = off)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    sys.setswitchinterval(0.001)  # receiver threads get the GIL back quickly while the main thread scores
    dev = pick_device(a.device)
    if dev == "cpu":
        torch.set_num_threads(a.threads)
    models, tree = load_models(a, dev)
    thr = a.thr
    if thr is None and a.thr_file:
        thr = json.load(open(a.thr_file))["thr_logit"]
    if thr is None:
        thr = 0.0
        if not a.calibrate:
            log("WARNING: no --thr/--thr_file, using thr_logit=0.0 (uncalibrated)")
    win, hop = int(a.win_s * FS), a.hop_s
    names = list(parse_map(a.ports if a.ports else a.ips))
    det = Detector(models, tree, thr, dev, names, a.m, a.n, a.wind_degraded_db, a.f0_consensus,
                   a.loss_degraded_pct, a.clip_frac, a.max_dead_mics, a.win_s)
    det.fusion = a.fusion
    ref = None
    if a.calibrate:
        if tree is not None:
            log("WARNING: site normalisation is not applied to the tree head")
        ref = ref_profile(det, a.ref_session, names)
        det.collect = []
    elif a.site_norm:
        sn = json.load(open(a.site_norm))
        if "site_delta" not in sn:
            sys.exit(f"ERROR: {a.site_norm} has no site_delta (old calibration): recalibrate with no drone flying")
        det.set_site_norm(sn["site_delta"])
        if a.thr is None and a.thr_file is None and sn.get(f"thr_logit_{a.fusion}") is not None:
            det.thr = thr = sn[f"thr_logit_{a.fusion}"]
        log(f"site normalisation ON ({a.site_norm}, arrays {list(sn['site_delta'])})")
        if sn.get("novelty_base") and not a.no_novelty:
            nt = a.novelty_thr if a.novelty_thr is not None else sn.get("novelty_thr")
            det.set_novelty(sn["novelty_base"], nt)
            log(f"novelty detector ON (thr {nt})")
        if tree is not None:
            log("WARNING: site normalisation is not applied to the tree head")
    # warm-up (CUDA init / cuDNN autotune / allocator) BEFORE the sockets exist, so neither the first update
    # is late nor packets pile up (and get dropped) in the kernel buffer meanwhile
    t0 = time.monotonic()
    det.score([np.random.default_rng(0).normal(0, 100, (9, win)).astype(np.float32)] * len(names))
    log(f"device={dev} models={len(models)} tree={'yes' if tree else 'no'} thr_logit={thr} "
        f"arrays={names} warm-up {1000 * (time.monotonic() - t0):.0f} ms")
    stop = threading.Event()
    raw_writer = RawPacketWriter(a.raw_dir, names) if a.raw_dir else None
    arrays, receivers = setup_ingest(a, stop, raw_writer=raw_writer)
    for r in receivers:
        r.start()
        log(f"listening on udp {a.bind}:{r.sock.getsockname()[1]}"
            + (f" for {r.fixed.name}" if r.fixed else f" for {', '.join(f'{v.name}@{k}' for k, v in r.by_ip.items())}"))
    from skyear.localize import AcousticLocalizer, HardwareBfTracker
    localizer = AcousticLocalizer()
    bf_tracker = None
    link = None
    if a.handshake:
        if a.ports:
            sys.exit("ERROR: --handshake needs the shared-port mode (--port 8088 --ips ...), not --ports")
        from array_link import ArrayLink
        ip_of = parse_map(a.ips)
        name_of = {ip: n for n, ip in ip_of.items()}
        bf_tracker = HardwareBfTracker(name_of)
        link = ArrayLink(list(ip_of.values()), audio_port=a.port,
                         last_rx=lambda ip: arrays[name_of[ip]].last_rx, log=log,
                         on_ctrl_packet=bf_tracker.feed_udp).start()
    logf = open(a.log, "a") if a.log else None
    meters = {k: LossMeter(a.loss_win_s) for k in arrays}

    def on_term(signum, frame):  # SIGTERM -> same clean path as Ctrl-C
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_term)
    t_start = time.monotonic()
    next_t = t_start + hop
    next_status = t_start + a.status_s if a.status_s > 0 else float("inf")
    n_upd = n_over = 0
    next_clip = t_start
    try:
        while True:
            dt = next_t - time.monotonic()
            if dt > 0:
                time.sleep(dt)
            t_tick = time.monotonic()
            if a.duration and t_tick - t_start >= a.duration:
                break
            raws, why, loss, newest = {}, {}, {}, {}
            for k, st in arrays.items():
                snap = st.snapshot()
                loss[k] = meters[k].update(t_tick, snap["rx"], snap["missing"])
                if snap["last_rx"] is None:
                    raws[k], why[k] = None, "no_packets"
                elif t_tick - snap["last_rx"] > a.stale_s:
                    raws[k], why[k] = None, "no_packets"
                    loss[k] = None
                else:
                    raws[k] = st.latest(win)
                    why[k] = "filling"
                    newest[k] = snap["last_rx"]
            msg = det.step(t_tick - t_start, raws, why, loss)
            rms_map = {}
            for k, arr_x in raws.items():
                if arr_x is not None and len(arr_x):
                    rms_map[k] = float(np.sqrt(np.mean(arr_x.astype(np.float32) ** 2))) / 32768.0
            hw_bf = bf_tracker.get_recent() if bf_tracker is not None else None
            loc = localizer.estimate(
                msg.get("per_array") or {},
                msg.get("novelty_per_array") or {},
                msg.get("arrays_alive") or [],
                rms_per_array=rms_map,
                hw_bf=hw_bf,
            )
            msg.update(loc)
            if a.clip_dir and t_tick >= next_clip:
                next_clip = t_tick + a.clip_every
                try:
                    os.makedirs(a.clip_dir, exist_ok=True)
                    for k, st in arrays.items():
                        if k in (msg.get("arrays_alive") or []):
                            c = st.latest(int(a.clip_s * FS))
                            if c is not None:
                                write_clip(os.path.join(a.clip_dir, f"{k}.wav"), c)
                except Exception as e:  # noqa: BLE001
                    log(f"WARNING: clip write failed: {e}")
            t_done = time.monotonic()
            msg["packet_loss_pct"] = loss
            msg["proc_ms"] = round(1000 * (t_done - t_tick), 1)
            used = [newest[k] for k in msg["arrays_alive"] if k in newest]
            msg["latency_ms"] = round(1000 * (t_done - min(used)), 1) if used else None
            msg["time"] = round(time.time(), 3)
            line = json.dumps(msg)
            try:
                print(line, flush=True)
            except BrokenPipeError:
                break
            if logf:
                logf.write(line + "\n")
                logf.flush()
            n_upd += 1
            proc = time.monotonic() - t_tick
            if proc > hop:
                n_over += 1
                log(f"WARNING: update took {1000 * proc:.0f} ms > hop {1000 * hop:.0f} ms "
                    f"(use --device cuda, fewer models, or a larger --hop_s)")
            next_t += hop
            if next_t < time.monotonic():  # fell behind: skip missed ticks instead of bursting
                next_t = time.monotonic() + hop
            if time.monotonic() >= next_status:
                next_status += a.status_s
                log("status " + json.dumps({k: st.snapshot() for k, st in arrays.items()}, default=str))
            for r in receivers:
                if r.error is not None:
                    raise SystemExit(f"receiver failed: {r.error!r}")
    except KeyboardInterrupt:
        log("interrupted, shutting down")
    finally:
        stop.set()
        if link:
            link.stop()
        for r in receivers:
            r.join(timeout=1.0)
            r.sock.close()
        if logf:
            logf.close()
        if raw_writer:
            raw_writer.close()
        summ = dict(updates=n_upd, overruns=n_over, arrays={k: st.snapshot() for k, st in arrays.items()},
                    unknown_sources={ip: c for r in receivers for ip, c in r.unknown.items()})
        for k, s in summ["arrays"].items():
            tot = s["rx"] + s["missing"]
            s["loss_pct_total"] = round(100.0 * s["missing"] / tot, 3) if tot else None
            s["last_rx"] = s["first_rx"] = None  # monotonic clock values: meaningless outside
        log("summary " + json.dumps(summ))
        if a.calibrate:
            f = np.array([v for v in det.fused_all if v == v])
            if len(f):
                out = dict(thr_logit=float(np.quantile(f, 0.995)), n_windows=int(len(f)), source="live",
                           note="99.5th percentile of fused logits on live site background", fusion=a.fusion)
                try:
                    sn = finish_calibration(det, ref, names)
                    if sn:
                        out.update(sn)
                        out["thr_logit"] = sn[f"thr_logit_{a.fusion}"]
                        out["note"] = ("site-normalised: 99.5th percentile of the normalised fused logit on live "
                                       "site background; use with --site_norm this_file")
                except Exception as e:  # noqa: BLE001
                    log(f"WARNING: site normalisation calibration failed: {e}")
                json.dump(out, open(a.calibrate, "w"), indent=1)
                log("calibration " + json.dumps({k: v for k, v in out.items() if k not in ("site_delta", "novelty_base")}))
            else:
                log("calibration: no windows scored, nothing written")


if __name__ == "__main__":
    main()
