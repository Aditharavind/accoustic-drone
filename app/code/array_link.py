"""Keeps the LS8026F arrays streaming: start packet + heartbeat every 40 ms + re-handshake when an array goes
silent. Protocol copied unchanged from DroneDetector_Jetson/array_stream.py, which recorded every .pkt file the
models were trained on.

  control: host (any port) -> array:8081   start = EB 90 3C 01 <audio port BE> <host control port BE>, 88 bytes
                                           heartbeat = EB 90 55 CC <counter LE> ..., 88 bytes, every 40 ms
  audio:   array -> host:<audio port> (default 8088), 1040-byte packets; arrays told apart by source IP
"""
import socket
import struct
import threading
import time

CONTROL_PORT, AUDIO_PORT = 8081, 8088
HB_INTERVAL, DEAD_AFTER, RETRY_EVERY = 0.04, 0.030, 0.100


class ArrayLink:
    def __init__(self, ips, audio_port=AUDIO_PORT, last_rx=None, log=print, on_ctrl_packet=None):
        """ips: list of array IPs. last_rx(ip) -> time.monotonic() of the newest audio packet (or None)."""
        self.ips = list(ips)
        self.audio_port = int(audio_port)
        self.last_rx = last_rx or (lambda ip: None)
        self.log = log
        self.on_ctrl_packet = on_ctrl_packet
        self.stop_event = threading.Event()
        self._ctr = {ip: 1 for ip in self.ips}
        self._ctr_lock, self._send_lock = threading.Lock(), threading.Lock()
        self.handshakes = {ip: 0 for ip in self.ips}

    def start(self):
        self.ctrl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.ctrl.bind(("0.0.0.0", 0))
        self.ctrl.settimeout(0.2)
        self.lport = self.ctrl.getsockname()[1]
        threading.Thread(target=self._ctrl_listener, daemon=True).start()
        for ip in self.ips:
            self._try_handshake(ip)
        for f in (self._heartbeat, self._watchdog):
            threading.Thread(target=f, daemon=True).start()
        self.log(f"handshake sent to {', '.join(self.ips)} (control :{CONTROL_PORT}, audio -> :{self.audio_port}, "
                 f"heartbeat every {HB_INTERVAL * 1000:.0f} ms)")
        return self

    def stop(self):
        self.stop_event.set()
        time.sleep(0.1)
        try:
            self.ctrl.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ packets
    def _next_ctr(self, ip):
        with self._ctr_lock:
            v = self._ctr[ip]
            self._ctr[ip] = (v % 0xFFFFFFFF) + 1
            return v

    @staticmethod
    def _make_hb(ctr, cmd=0):
        p = bytearray(88)
        p[0:4] = b"\xEB\x90\x55\xCC"
        struct.pack_into("<I", p, 4, ctr)
        p[8] = 0x9C
        p[9] = (p[4] + p[5] + p[6] + p[7]) & 0xFF
        struct.pack_into("<H", p, 10, cmd & 0xFFFF)
        struct.pack_into("<I", p, 12, 0x00030006)
        p[54] = 0x10
        p[55] = 0xFF
        return bytes(p)

    def _make_start(self):
        p = bytearray(88)
        p[0:4] = b"\xEB\x90\x3C\x01"
        p[4], p[5] = (self.audio_port >> 8) & 0xFF, self.audio_port & 0xFF
        p[6], p[7] = (self.lport >> 8) & 0xFF, self.lport & 0xFF
        return bytes(p)

    def _send(self, pkt, ip):
        with self._send_lock:
            self.ctrl.sendto(pkt, (ip, CONTROL_PORT))

    def _try_handshake(self, ip):
        try:
            self._send(self._make_start(), ip)
            for _ in range(9):
                self._send(self._make_hb(self._next_ctr(ip)), ip)
                time.sleep(0.002)
            self.handshakes[ip] += 1
        except OSError:
            pass

    # ------------------------------------------------------------------ threads
    def _ctrl_listener(self):
        while not self.stop_event.is_set():
            try:
                data, addr = self.ctrl.recvfrom(4096)
                if self.on_ctrl_packet is not None:
                    self.on_ctrl_packet(addr[0], data)
            except (socket.timeout, ConnectionResetError):
                continue
            except OSError:
                break

    def _heartbeat(self):
        nt = time.perf_counter()
        while not self.stop_event.is_set():
            for ip in self.ips:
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
        last_try = {ip: 0.0 for ip in self.ips}
        while not self.stop_event.is_set():
            now = time.monotonic()
            for ip in self.ips:
                lr = self.last_rx(ip)
                if (lr is None or now - lr > DEAD_AFTER) and now - last_try[ip] >= RETRY_EVERY:
                    self._try_handshake(ip)
                    last_try[ip] = time.monotonic()
            time.sleep(0.005)
