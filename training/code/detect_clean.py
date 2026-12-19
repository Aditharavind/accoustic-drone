"""SkyEar presence with generator rejection. Replay a session or listen to live arrays."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
import torch

from detect_presence import load_session, MICS
from skyear.clean_presence import CleanPresence, DecisionState
from skyear.presence import FS, HOP, WIN

BOARDS = ('A8', 'B2', 'C9')


def emit(row):
    print(json.dumps(row, allow_nan=False), flush=True)


def summary(rows):
    windows = [r for r in rows if 't_s' in r]
    blind = sum(r['state']=='BLIND' for r in windows)
    starts = [r['t_s'] for r in windows if r['alarm_onset']]
    result = 'BLIND' if blind == len(windows) else ('DRONE_ALERT' if starts else 'NO_ALERT')
    return dict(result=result, alarm_onsets_s=starts, alarm_seconds=sum(r['alarm'] for r in windows)*HOP/FS,
                windows=len(windows), blind_windows=blind,
                degraded_windows=sum(r['state']=='DEGRADED' for r in windows))


def live_updates(detector, args):
    from live import build_window, parse_map, setup_ingest
    names = parse_map(args.ports or args.ips)
    if not names or not set(names) <= set(BOARDS) or len(set(names.values())) != len(names):
        raise ValueError('Use a distinct input for each named board A8, B2 or C9')
    sys.setswitchinterval(.001)
    state = DecisionState(detector.config)
    # Warm up inference before starting packet capture.
    dummy = np.random.default_rng(0).normal(0, 100, (WIN, 9)).astype('f')
    detector.step(DecisionState(detector.config), 0., [dummy]*3)
    stop = threading.Event()
    boards, receivers = setup_ingest(args, stop)
    last = {}
    ready = {}
    try:
        for receiver in receivers:
            receiver.start()
        start = time.monotonic()
        tick = start + HOP/FS
        while True:
            time.sleep(max(0., tick-time.monotonic()))
            now = time.monotonic()
            if args.duration and now-start >= args.duration:
                return
            for receiver in receivers:
                if receiver.error is not None:
                    raise RuntimeError('UDP receiver failed') from receiver.error
            if now - tick >= HOP/FS:
                state.reset()
            arrays = []
            for name in BOARDS:
                board = boards.get(name)
                x = None
                if board is not None:
                    snap = board.snapshot()
                    prev = last.get(name)
                    # After a device resync or a reception outage require a
                    # fresh window. Never count stale audio as another vote.
                    if snap['last_rx'] is None or now-snap['last_rx'] > HOP/FS or (
                            prev and (snap['resyncs'] != prev['resyncs'] or snap['head'] == prev['head'])):
                        ready[name] = snap['head'] + WIN
                    elif snap['head'] >= ready.get(name, WIN):
                        raw = board.latest(WIN)
                        if raw is not None:
                            x = build_window(raw).T.astype(np.float16)
                            dead = raw[-HOP:].std(0) < 1
                            if dead.sum() >= 64 or dead[MICS].sum() >= 4:
                                x = None
                    last[name] = snap
                arrays.append(x)
            row = detector.step(state, round(now-start, 3), arrays)
            row['proc_ms'] = round((time.monotonic()-now)*1000, 1)
            yield row
            tick += HOP/FS
            if tick < time.monotonic():
                state.reset()
                tick = time.monotonic()+HOP/FS
    finally:
        stop.set()
        for r in receivers:
            if r.is_alive():
                r.join(timeout=1)
            r.sock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--session', type=Path)
    src.add_argument('--live', action='store_true')
    parser.add_argument('--windows', action='store_true', help='Print each decision during replay')
    parser.add_argument('--bind', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--ips', default='A8=192.168.0.8,B2=192.168.0.2,C9=192.168.0.9')
    parser.add_argument('--ports', help='Separate UDP ports, e.g. A8=5001,B2=5002,C9=5003')
    parser.add_argument('--duration', type=float, default=0., help='Live seconds, zero runs until stopped')
    parser.set_defaults(ring_s=5., max_fill_pkts=4000, rcvbuf=32 << 20)
    args = parser.parse_args()
    if args.session and not args.session.is_dir():
        parser.error('Recording folder does not exist')
    torch.set_num_threads(4)
    cfg = json.loads(Path('runs/clean_presence/config.json').read_text())
    detector = CleanPresence(cfg, device='cpu')
    if args.live:
        try:
            for row in live_updates(detector, args):
                emit(row)
        except KeyboardInterrupt:
            pass
    else:
        rows = list(detector.replay(load_session(args.session)))
        if args.windows:
            for row in rows:
                emit(row)
        else:
            emit(summary(rows))


if __name__ == '__main__':
    main()
