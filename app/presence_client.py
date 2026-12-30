"""App transport for the presence ensemble. One worker and one UDP owner per live run."""
import collections
import contextlib
import datetime
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import threading
import time

from presence_worker import BOARDS, HEADER, LEARN_ID, TEMP_ID, temperature_c

ROOT = Path(__file__).resolve().parent
PRESET = "SkyEar 8 Hybrid"
FIELD = "SkyEar 8 Field"
BPF = "SkyEar 8 BPF"
BPF_V2 = "SkyEar BPF v2"
PRESETS = [PRESET, BPF_V2, BPF, "SkyEar 8 Traffic", "SkyEar 8", FIELD]
ANGLE_DEMO = "Angle check · synthetic · 60° / +20°"
DEMO = "Rotor demo · 24 s"
SERVER = "This PC · CPU"
STOP = object()


def command(mode, device, selected, temp=32., v2=True):
    version = v2 if v2 in ("field","traffic","bpf","bpf_v2") else "v2" if v2 else "v1"
    temp = temperature_c(temp)
    if device != SERVER or mode not in ("live","recording","hover","hover-fast","angle","angle-fast"):
        raise ValueError("Invalid local model configuration.")
    mask = sum(1 << i for i,k in enumerate(BOARDS) if k in selected)
    return [sys.executable, "-I", "-B", "-u", str(ROOT/"presence_worker.py"),
            str(ROOT/"release"), mode, str(mask), str(temp), version]


def validate_route(ips):
    for ip in ips.values():
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
            route.connect((ip, 8081))
            local = route.getsockname()[0]
            if not local.startswith("192.168.0.") or local in ips.values():
                raise RuntimeError("Connect array Ethernet and check the PC's 192.168.0.x address.")


def capture(ips, stop, send, *, host="", port=8088, link_factory=None):
    """Send unchanged microphone packets. The inference worker owns all signal processing."""
    from array_link import ArrayLink
    by_ip = {v: BOARDS.index(k)+1 for k, v in ips.items()}
    received = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
        try:
            sock.bind((host, port))
        except OSError as exc:
            raise RuntimeError(f"Cannot use UDP {port}. Stop any other array capture.") from exc
        sock.settimeout(.003)
        link = (link_factory or ArrayLink)(list(by_ip), audio_port=port, last_rx=received.get, log=lambda *_:None)
        try:
            link.start()
            t0 = time.monotonic()
            tick, flush = t0+.5, t0+.008
            packets = {i:[] for i in by_ip.values()}
            while not stop.is_set():
                try:
                    data, addr = sock.recvfrom(2048)
                    ix = by_ip.get(addr[0])
                    if ix and len(data) == 1040:
                        received[addr[0]] = time.monotonic()
                        packets[ix].append(data)
                except socket.timeout:
                    pass
                now = time.monotonic()
                if now < flush and now < tick:
                    continue
                chunks = []
                for i, group in packets.items():
                    if group:
                        for j in range(0,len(group),256):
                            batch = group[j:j+256]
                            chunks.extend([HEADER.pack(time.time(), i, len(batch)), *batch])
                        group.clear()
                if now >= tick:
                    chunks.append(HEADER.pack(time.time(), 0, 0))
                    tick = max(tick+.5, now+.25)
                if chunks:
                    send(b"".join(chunks))
                flush = now+.008
        finally:
            link.stop()


def recording(folder, names, stop, output, pace):
    """Stream .pkt input in bounded 0.5 s blocks without copying the recording to disk."""
    with contextlib.ExitStack() as stack:
        files = {}
        for i, k in enumerate(BOARDS, 1):
            path = Path(folder) / (k + ".pkt")
            if k in names and path.is_file():
                files[i] = stack.enter_context(path.open("rb"))
        if not files:
            raise ValueError("No selected array recordings in this folder.")
        start = time.monotonic()
        hop = 0
        while not stop.is_set():
            hop += 1
            rows = {i:f.read(2000 * 1048) for i,f in files.items()}
            if not any(rows.values()):
                break
            if any(len(buf)%1048 for buf in rows.values()):
                raise ValueError("Incomplete .pkt record at the end of this file.")
            stamp = hop*.5
            for i, data in rows.items():
                if data:
                    output.write(HEADER.pack(stamp, i, len(data)//1048))
                    output.write(data)
            if pace and stop.wait(max(0, start+stamp-time.monotonic())):
                break
            output.write(HEADER.pack(stamp, 0, 0))
            output.flush()


class Session:
    def __init__(self, device, ips, folder=None, replay=False, temperature=32., preset=PRESET):
        self.preset = preset
        self.temperature = temperature_c(temperature)
        self.device, self.ips, self.folder, self.replay = device, ips, folder, replay
        self.mode = "live" if folder is None else "recording"
        if folder == ANGLE_DEMO:
            self.mode = "angle" if replay else "angle-fast"
        if folder == DEMO:
            self.mode = "hover" if replay else "hover-fast"

        self.stop = threading.Event()
        self.ready = threading.Event()
        self.results = queue.Queue(maxsize=32)
        self.parts = queue.Queue(maxsize=48)
        self.error = ""
        self.stderr = collections.deque(maxlen=10)
        self.threads = []
        self.close_lock = threading.Lock()
        self.proc = None

    def _thread(self, target):
        def run():
            try:
                target()
            except Exception as exc:
                if not self.stop.is_set() and not self.error:
                    self.error = str(exc) or type(exc).__name__
        th = threading.Thread(target=run, name="presence-"+target.__name__, daemon=True)
        self.threads.append(th)
        th.start()

    def _read(self):
        for line in self.proc.stdout:
            item = json.loads(line)
            if item.get("ready"):
                self.ready.set()
                continue
            if self.stop.is_set():
                return
            self.results.put(item, timeout=3)
        self.proc.wait(timeout=4)
        self.results.put(STOP, timeout=3)

    def _stderr(self):
        for line in self.proc.stderr:
            self.stderr.append(line.decode(errors="replace").strip())

    def _send(self, data):
        try:
            self.parts.put_nowait(data)
        except queue.Full:
            raise RuntimeError("Audio link fell behind. Check CPU load and restart.")

    def set_temperature(self, value):
        if self.mode != "live" or self.stop.is_set():
            raise RuntimeError("Temperature can change during live audio only")
        value = temperature_c(value)
        self._send(HEADER.pack(value, TEMP_ID, 0))
        self.temperature = value

    def learn_site(self, duration_s=15.0):
        if self.mode != "live" or self.stop.is_set():
            raise RuntimeError("Site noise learning is available during live audio only")
        self._send(HEADER.pack(float(duration_s), LEARN_ID, 0))

    def _writer(self):
        if self.folder is not None:
            recording(self.folder, self.ips, self.stop, self.proc.stdin, self.replay)
            self.proc.stdin.close()
        else:
            while not self.stop.is_set():
                try:
                    data = self.parts.get(timeout=.25)
                except queue.Empty:
                    continue
                self.proc.stdin.write(data)
                self.proc.stdin.flush()

    def _capture(self):
        capture(self.ips, self.stop, self._send)

    def rows(self):
        if not self.ips:
            raise ValueError("Select at least one array.")
        if self.mode == "live":
            validate_route(self.ips)
        version={PRESET:True, "SkyEar 8 Traffic":"traffic", "SkyEar 8":False, FIELD:"field", BPF:"bpf", BPF_V2:"bpf_v2"}[self.preset]
        cmd=command(self.mode,self.device,self.ips,self.temperature,version)
        import array_layout
        # Each worker owns one immutable snapshot, including temperature rebuilds.
        layout=array_layout.load()
        cmd.append(json.dumps(array_layout.values(layout),allow_nan=False,separators=(',',':')))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._thread(self._stderr)
        self._thread(self._read)
        started = last = time.monotonic()
        streaming = False
        try:
            while not self.stop.is_set():
                if self.error:
                    raise RuntimeError(self.error)
                if not streaming and self.ready.is_set():
                    if not self.mode.startswith(("hover","angle")):
                        self._thread(self._writer)
                    if self.mode == "live":
                        self._thread(self._capture)
                    streaming = True
                    last = time.monotonic()
                try:
                    item = self.results.get(timeout=.12)
                except queue.Empty:
                    if not streaming and time.monotonic()-started > 90:
                        raise RuntimeError("The inference worker did not start. Run Check_model.bat for diagnostics.")
                    if streaming and time.monotonic()-last > (1.6 if self.mode == "live" else 12):
                        raise RuntimeError("Inference timed out. Check CPU load and press Start again.")
                    continue
                if item is STOP:
                    if self.proc.returncode or self.mode == "live" or not streaming:
                        tail = " ".join(self.stderr)[-220:] or "Run Check_model.bat for diagnostics."
                        raise RuntimeError("Worker stopped. "+tail)
                    return
                last = time.monotonic()
                if self.mode == "live" and not -.15 <= time.time()-item["captured_at"] <= 1.25:
                    raise RuntimeError("Stale result. Check CPU load and press Start again.")
                item.update(source="replay" if self.replay else self.mode, device=self.device,
                            utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds"))
                item["arrays_alive"] = [k for k,b in item["boards"].items() if b["status"] in ("OK","LOSSY")]
                for k in set(BOARDS)-set(self.ips):
                    item["boards"][k]["status"] = "DISABLED"
                yield item
        finally:
            self.close()

    def close(self):
        with self.close_lock:
            if self.stop.is_set() and getattr(self, "_closed", False):
                return
            self.stop.set()
            proc = self.proc
            if not proc:
                return
            self._closed = True
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=.4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        for th in self.threads:
            th.join(timeout=.4)
        for pipe in (proc.stdout,proc.stderr,proc.stdin):
            try:
                pipe.close()
            except OSError:
                pass
