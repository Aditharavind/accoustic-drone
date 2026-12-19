"""Read-only loopback dashboard. Never report a stale alarm or a stale all-clear."""
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread, Lock
import json, time, math
from stream import unknown

TTL = 1.5

def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

class Monitor:
    def __init__(self, profile):
        self.lock = Lock()
        self.latest = unknown(None, 'Starting receiver')
        self.history = deque(maxlen=120)
        self.events = deque(maxlen=8)
        self.latencies = deque(maxlen=120)
        self.updated = None
        self.total = self.alarms = self.blind = self.missed = 0
        self.profile = profile

    def publish(self, row):
        with self.lock:
            self.total += 1
            self.latest = row.copy()
            self.updated = time.monotonic()
            self.history.append(row['drone_present'])
            if row['drone_present'] is None:
                self.blind += 1
            else:
                self.latencies.append(row['proc_ms'])
            if row.get('reason') == 'Processing deadline missed':
                self.missed += 1
            if row['alarm_onset']:
                self.alarms += 1
                self.events.appendleft(row['utc'])

    def status(self):
        with self.lock:
            age = None if self.updated is None else time.monotonic()-self.updated
            alive = age is not None and age < TTL
            row = dict(self.latest) if alive else unknown(None,'No recent updates')
            return dict(row, profile=self.profile, alive=alive, age_s=age, updates=self.total,
                        history=list(self.history) if alive else [], events=list(self.events),
                        alarms=self.alarms, unavailable=self.blind, missed=self.missed,
                        p95_ms=sorted(self.latencies)[math.ceil(.95*len(self.latencies))-1] if self.latencies else None)

def serve(monitor, port):
    page = Path(__file__).with_name('dashboard.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(2.)
        def log_message(self, *args):
            pass
        def do_GET(self):
            if self.headers.get('Host','').split(':')[0] not in ('localhost','127.0.0.1'):
                self.send_error(403)
                return
            path = self.path.split('?',1)[0]
            status = monitor.status()
            code = 200
            if path=='/':
                data, mime = page, 'text/html'
            elif path in ('/api/status','/livez','/healthz'):
                if path=='/healthz' and status['state']!='OK' or path=='/livez' and not status['alive']:
                    code = 503
                data = json.dumps(status, allow_nan=False).encode()
                mime = 'application/json'
            else:
                self.send_error(404)
                return
            self.send_response(code)
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.send_header('Content-Type', mime+'; charset=utf-8')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (TimeoutError, ConnectionError):
                pass
    server = ThreadingHTTPServer(('127.0.0.1',port), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    return server
