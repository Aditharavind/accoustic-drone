"""
Raw capture engine for the 3 LS8026F arrays (128 mics each, 16 kHz, int16).

- Always receives all arrays (for the live display / channel health).
- While recording, every UDP packet is written to disk EXACTLY as received:
      record = float64 arrival time (perf_counter, s) + 1040 raw packet bytes
  (1040 = 16-byte header + 512 int16 samples = 4 time samples x 128 mics)
- No beamforming, no noise reduction, nothing discarded.

Load a recording later:
    from array_stream import load_raw
    t, x, hdr = load_raw(r"...\\C9.pkt")      # x: (n_samples, 128) int16
"""
import socket, struct, time, threading, collections
import numpy as np

CONTROL_PORT, AUDIO_PORT = 8081, 8088
PKT_LEN, HDR_LEN, N_MICS = 1040, 16, 128
FS = 16000
PKT_PER_S = FS / 4.0
REC_DTYPE = np.dtype([('t', '<f8'), ('pkt', 'u1', PKT_LEN)])
BYTES_PER_S_PER_ARRAY = PKT_PER_S * REC_DTYPE.itemsize        # ~4.2 MB/s
HB_INTERVAL, DEAD_AFTER, RETRY_EVERY = 0.04, 0.030, 0.100
RING_LEN = 8192
FFT_LEN = 2048


def packets_to_samples(raw, layout='time_major'):
    """raw: (n_pkt, 1040) uint8  ->  (n_pkt*4, 128) int16."""
    s = np.ascontiguousarray(raw[:, HDR_LEN:]).view('<i2')
    n = len(raw)
    if layout == 'time_major':                      # [t0 m0..m127, t1 m0..m127, ...]
        return s.reshape(n * 4, N_MICS)
    return s.reshape(n, N_MICS, 4).transpose(0, 2, 1).reshape(n * 4, N_MICS)   # [m0 t0..t3, m1 ...]


SEQ_OFFSET = 4          # header bytes 4..7 = packet sequence counter (uint32 LE), confirmed 2026-11-07


def packet_seq(pkt):
    return pkt[:, SEQ_OFFSET:SEQ_OFFSET + 4].copy().view('<u4')[:, 0].astype(np.int64)


def clean_order(seq):
    """Indices of packets to keep: drops stale packets from the device buffer that arrive interleaved
    right after (re)connecting, and duplicates. Returns (keep_idx, n_missing, n_dropped)."""
    if len(seq) == 0:
        return np.zeros(0, np.int64), 0, 0
    prev_max = np.concatenate([[-1], np.maximum.accumulate(seq)[:-1]])
    keep = np.where(seq > prev_max)[0]
    s = seq[keep]
    d = np.diff(s)
    big = np.where(d > 100)[0]                       # a lone stale packet at the very start
    if len(big) and big[0] < max(5, len(s) // 100):
        keep, s = keep[big[0] + 1:], s[big[0] + 1:]
        d = np.diff(s)
    return keep, int(np.sum(d[d > 1] - 1)), int(len(seq) - len(keep))


def load_raw(path, layout='time_major', clean=True, fill_gaps=True):
    """Return (t, x, info).
    t: arrival time per packet, x: (n_samples, 128) int16 (mic channel k = column k-1).
    clean: remove stale/duplicate packets using the sequence counter.
    fill_gaps: insert zeros for missing packets so that sample index = true time (needed to align arrays)."""
    r = np.fromfile(path, dtype=REC_DTYPE)
    seq = packet_seq(r['pkt'])
    info = dict(packets=len(r), missing=0, dropped=0, first_seq=None)
    if clean and len(r):
        keep, info['missing'], info['dropped'] = clean_order(seq)
        r, seq = r[keep], seq[keep]
    if len(r):
        info['first_seq'] = int(seq[0])
    x = packets_to_samples(r['pkt'], layout)
    t = r['t']
    if clean and fill_gaps and info['missing']:
        full = np.zeros((int(seq[-1] - seq[0] + 1) * 4, N_MICS), np.int16)
        pos = ((seq - seq[0]) * 4)[:, None] + np.arange(4)
        full[pos.ravel()] = x
        tf = np.full(int(seq[-1] - seq[0] + 1), np.nan)
        tf[seq - seq[0]] = t
        x, t = full, tf
    return t, x, info


def file_seq_stats(path):
    """Fast packet statistics of a .pkt file (reads only the headers)."""
    mm = np.memmap(path, dtype=REC_DTYPE, mode='r')
    if len(mm) == 0:
        return dict(packets=0, unique=0, missing=0, dropped=0)
    seq = packet_seq(np.asarray(mm['pkt'][:, :HDR_LEN]))
    del mm
    keep, missing, dropped = clean_order(seq)
    return dict(packets=len(seq), unique=len(keep), missing=missing, dropped=dropped)


def layout_score(x):
    """Lag-1 correlation per mic (median). Correct layout -> high (smooth audio), wrong -> ~0."""
    x = x.astype(np.float64) - x.mean(0)
    return float(np.median((x[1:] * x[:-1]).sum(0) / ((x ** 2).sum(0) + 1e-9)))


class _Ring:
    def __init__(self):
        self.buf = np.zeros((RING_LEN, N_MICS), np.float32)
        self.w = 0
        self.lock = threading.Lock()

    def write(self, x):
        n = len(x)
        if n >= RING_LEN:
            x, n = x[-RING_LEN:], RING_LEN
        with self.lock:
            i = self.w % RING_LEN
            k = min(n, RING_LEN - i)
            self.buf[i:i + k] = x[:k]
            if k < n:
                self.buf[:n - k] = x[k:]
            self.w += n

    def last(self, n):
        with self.lock:
            if self.w < n:
                return None
            idx = np.arange(self.w - n, self.w) % RING_LEN
            return self.buf[idx].copy()


class ArrayStream:
    def __init__(self, arrays, layout='time_major', sim=False):
        """arrays: dict ip -> name, e.g. {'192.168.0.9': 'C9', ...}"""
        self.arrays = dict(arrays)
        self.layout = layout
        self.sim = sim
        self.stop_event = threading.Event()
        self.pending = {ip: collections.deque() for ip in self.arrays}
        self.rings = {ip: _Ring() for ip in self.arrays}
        self.pkt_total = {ip: 0 for ip in self.arrays}
        self.last_pkt = {ip: 0.0 for ip in self.arrays}
        self.rate = {ip: 0.0 for ip in self.arrays}
        self.clip = {ip: 0 for ip in self.arrays}
        self.rec_lock = threading.Lock()
        self.rec_files = {}
        self.rec_pkts = {}
        self.rec_t0 = None
        self.rec_t1 = None
        self.sim_drone_amp = 0.0                    # simulation only
        self._counters = {ip: 1 for ip in self.arrays}
        self._ctr_lock, self._send_lock = threading.Lock(), threading.Lock()
        self.error = None

    # ------------------------------------------------------------ public
    def start(self):
        if self.sim:
            threading.Thread(target=self._sim_feeder, daemon=True).start()
        else:
            self.ctrl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.ctrl.bind(('0.0.0.0', 0))
            self.ctrl.settimeout(0.2)
            self.lport = self.ctrl.getsockname()[1]
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 * 1024 * 1024)
            try:
                self.sock.bind(('0.0.0.0', AUDIO_PORT))
            except OSError as e:
                self.error = (f"Cannot open UDP port {AUDIO_PORT} ({e}). Close appcdls2 / beam_track / "
                              f"live_spectrogram / record_raw and restart.")
                raise RuntimeError(self.error)
            self.sock.settimeout(0.1)
            for f in (self._receiver, self._ctrl_listener):
                threading.Thread(target=f, daemon=True).start()
            for ip in self.arrays:
                try:
                    self._handshake(ip)
                except OSError:
                    pass
            for f in (self._heartbeat, self._watchdog):
                threading.Thread(target=f, daemon=True).start()
        threading.Thread(target=self._processor, daemon=True).start()

    def stop(self):
        self.stop_event.set()
        time.sleep(0.15)
        self.stop_recording()
        if not self.sim:
            for s in (self.sock, self.ctrl):
                try:
                    s.close()
                except Exception:
                    pass

    def start_recording(self, paths):
        """paths: dict ip -> file path."""
        with self.rec_lock:
            self.rec_files = {ip: open(p, 'wb') for ip, p in paths.items()}
            self.rec_pkts = {ip: 0 for ip in paths}
            self.rec_t1 = None
            self.rec_t0 = time.perf_counter()

    def stop_recording(self):
        if not self.rec_files:
            return {}, 0.0
        self.rec_t1 = time.perf_counter()           # packets after this moment are not written
        time.sleep(0.08)                            # let the processor flush packets that arrived before it
        with self.rec_lock:
            for f in self.rec_files.values():
                f.close()
            out = dict(self.rec_pkts)
            dur = self.rec_t1 - self.rec_t0
            self.rec_files, self.rec_t0, self.rec_t1 = {}, None, None
        return out, dur

    @property
    def recording(self):
        return bool(self.rec_files)

    def alive(self, ip):
        return time.perf_counter() - self.last_pkt[ip] < 0.5

    def level(self, ip):
        """(median mic level dBFS, per-mic RMS dBFS array, n dead, n clipping) from the last 0.25 s."""
        x = self.rings[ip].last(4096)
        if x is None:
            return None
        x = x - x.mean(0)
        rms = np.sqrt((x ** 2).mean(0)) + 1e-3
        db = 20 * np.log10(rms / 32768.0)
        med = float(np.median(db))
        dead = int(np.sum(db < med - 20))
        return med, db, dead, self.clip[ip]

    def spectrum(self, ip):
        x = self.rings[ip].last(FFT_LEN)
        if x is None:
            return None
        x = x - x.mean(0)
        w = np.hanning(FFT_LEN).astype(np.float32)[:, None]
        p = np.abs(np.fft.rfft(x * w, axis=0)) ** 2
        return 10 * np.log10(p.mean(1) / float((w ** 2).sum()) + 1e-6)

    # ------------------------------------------------------------ internal
    def _processor(self):
        last_rate_t = time.perf_counter()
        last_cnt = dict(self.pkt_total)
        while not self.stop_event.is_set():
            time.sleep(0.02)
            for ip, dq in self.pending.items():
                n = len(dq)
                if not n:
                    continue
                items = [dq.popleft() for _ in range(n)]
                ts = np.fromiter((it[0] for it in items), np.float64, n)
                raw = np.frombuffer(b''.join(it[1] for it in items), np.uint8).reshape(n, PKT_LEN)
                with self.rec_lock:
                    f = self.rec_files.get(ip)
                    if f is not None:
                        m = ts >= self.rec_t0
                        if self.rec_t1 is not None:
                            m &= ts < self.rec_t1
                        if m.any():
                            rec = np.empty(int(m.sum()), REC_DTYPE)
                            rec['t'], rec['pkt'] = ts[m], raw[m]
                            f.write(rec.tobytes())
                            self.rec_pkts[ip] += len(rec)
                x = packets_to_samples(raw, self.layout)
                self.clip[ip] = int(np.sum(np.abs(x).max(0) >= 32700))
                self.rings[ip].write(x.astype(np.float32))
            now = time.perf_counter()
            if now - last_rate_t >= 1.0:
                for ip in self.arrays:
                    self.rate[ip] = (self.pkt_total[ip] - last_cnt[ip]) / (now - last_rate_t)
                last_cnt, last_rate_t = dict(self.pkt_total), now

    def _push(self, ip, t, data):
        self.pending[ip].append((t, data))
        self.pkt_total[ip] += 1
        self.last_pkt[ip] = t

    def _receiver(self):
        """Never dies on a network error (an oversized / odd packet used to kill it silently).
        self.seen counts every packet by (source ip, length) - shown in the app when no audio arrives."""
        pc = time.perf_counter
        self.seen = {}
        self.rx_errors = 0
        while not self.stop_event.is_set():
            try:
                data, addr = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError as e:
                if self.stop_event.is_set():
                    break
                self.rx_errors += 1
                self.last_rx_error = repr(e)
                time.sleep(0.001)
                continue
            key = (addr[0], len(data))
            self.seen[key] = self.seen.get(key, 0) + 1
            if len(data) == PKT_LEN and addr[0] in self.pending:
                self._push(addr[0], pc(), data)

    def _next_ctr(self, ip):
        with self._ctr_lock:
            v = self._counters[ip]
            self._counters[ip] = (v % 0xFFFFFFFF) + 1
            return v

    @staticmethod
    def _make_hb(ctr, cmd=0):
        p = bytearray(88)
        p[0:4] = b'\xEB\x90\x55\xCC'
        struct.pack_into('<I', p, 4, ctr)
        p[8] = 0x9C
        p[9] = (p[4] + p[5] + p[6] + p[7]) & 0xFF
        struct.pack_into('<H', p, 10, cmd & 0xFFFF)
        struct.pack_into('<I', p, 12, 0x00030006)
        p[54] = 0x10
        p[55] = 0xFF
        return bytes(p)

    def _make_start(self):
        p = bytearray(88)
        p[0:4] = b'\xEB\x90\x3C\x01'
        p[4], p[5] = (AUDIO_PORT >> 8) & 0xFF, AUDIO_PORT & 0xFF
        p[6], p[7] = (self.lport >> 8) & 0xFF, self.lport & 0xFF
        return bytes(p)

    def _send(self, pkt, ip):
        with self._send_lock:
            self.ctrl.sendto(pkt, (ip, CONTROL_PORT))

    def _handshake(self, ip):
        self._send(self._make_start(), ip)
        for _ in range(9):
            self._send(self._make_hb(self._next_ctr(ip)), ip)
            time.sleep(0.002)

    def _ctrl_listener(self):
        while not self.stop_event.is_set():
            try:
                self.ctrl.recvfrom(4096)
            except (socket.timeout, ConnectionResetError):
                continue
            except OSError:
                break

    def _heartbeat(self):
        nt = time.perf_counter()
        while not self.stop_event.is_set():
            for ip in self.arrays:
                try:
                    self._send(self._make_hb(self._next_ctr(ip)), ip)
                except OSError:
                    pass
            nt += HB_INTERVAL
            d = nt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            else:
                nt = time.perf_counter()

    def _watchdog(self):
        last_try = {ip: 0.0 for ip in self.arrays}
        while not self.stop_event.is_set():
            now = time.perf_counter()
            for ip in self.arrays:
                if now - self.last_pkt[ip] > DEAD_AFTER and now - last_try[ip] >= RETRY_EVERY:
                    try:
                        self._handshake(ip)
                    except OSError:
                        pass
                    last_try[ip] = time.perf_counter()
            time.sleep(0.005)

    def _sim_feeder(self):
        """Fake arrays for testing the interface without hardware (packets in the same format)."""
        seq = {ip: 1 for ip in self.arrays}
        hdr = bytearray(HDR_LEN)
        hdr[8:12] = b'\xEB\x90\x3F\x01'
        sent = 0
        t_start = time.perf_counter()
        rng = np.random.default_rng(1)
        noise = rng.normal(0, 200, (FS, N_MICS)).astype(np.float32)     # 1 s of noise, reused
        while not self.stop_event.is_set():
            time.sleep(0.02)
            n_pkt = int((time.perf_counter() - t_start) * PKT_PER_S) - sent   # keep the real 4000 pkt/s rate
            if n_pkt <= 0:
                continue
            t_idx = sent * 4 + np.arange(n_pkt * 4)
            t = t_idx / FS
            tone = sum(np.sin(2 * np.pi * 180 * k * t) / k for k in range(1, 9)) * self.sim_drone_amp
            now = time.perf_counter()
            for j, ip in enumerate(self.arrays):
                x = noise[(t_idx + 5000 * j) % FS] + (tone * (1.0 - 0.3 * j))[:, None]
                pk = np.clip(x, -32768, 32767).astype('<i2').reshape(n_pkt, 4 * N_MICS)
                for row in pk:
                    struct.pack_into('<I', hdr, 4, seq[ip])
                    seq[ip] += 1
                    self._push(ip, now, bytes(hdr) + row.tobytes())
            sent += n_pkt
