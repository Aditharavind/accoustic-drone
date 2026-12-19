"""Replay recorded SkyEar packets. One JSON update per 0.5 s, timestamps at window ends."""
import argparse
import json
from pathlib import Path
import sys
import subprocess
import tempfile

import numpy as np
from skyear.gpu_health import sample, skip_reason
from skyear.pkt import read_pkt
from skyear.presence import FS

MICS = [0, 18, 36, 54, 73, 91, 109, 127]


def read_array(path):
    raw, qc = read_pkt(str(path))
    if qc['discontinuities']:
        print(f'{path.name} excluded after packet counter discontinuities', file=sys.stderr)
        return None, None
    # Same precision as the feature cache. Avoid holding a full float32 copy of all 128 channels.
    x = np.empty((len(raw), 9), np.float16)
    x[:, 0] = raw.mean(1, dtype=np.float32)
    x[:, 1:] = raw[:, MICS]
    return x, qc['t0']


def load_session(path):
    meta = json.loads((path/'meta.json').read_text()) if (path/'meta.json').exists() else {}
    layout = meta.get('layout', {}).get('arrays', {})
    arrays, starts = [], []
    for name in ['A8', 'B2', 'C9']:
        pkt = path / (name + '.pkt')
        if not pkt.exists() or not layout.get(name, {}).get('enabled', True):
            arrays.append(None)
            starts.append(None)
            continue
        x, t = read_array(pkt)
        arrays.append(x)
        starts.append(t)
    # Arrival timestamps have packet jitter. Correct only offsets larger than 10 ms.
    available = [v for v in starts if v is not None]
    if available and max(available)-min(available) > .01:
        for j, t in enumerate(starts):
            if t is not None:
                offset = round((t-min(available))*FS)
                if offset > 5*FS:
                    print('Unaligned array excluded', file=sys.stderr)
                    arrays[j] = None
                else:
                    arrays[j] = np.pad(arrays[j], ((offset, 0), (0, 0)))
    return arrays


def gpu_replay(args):
    """Isolate driver failures and publish output only after a complete replay."""
    reason = skip_reason(sample())
    if reason:
        print(f'CPU replay selected ({reason})', file=sys.stderr)
        return False
    cmd = [sys.executable, str(Path(__file__).resolve()), '--session', str(args.session),
           '--config', str(args.config), '--gpu-worker']
    with tempfile.TemporaryFile() as result:
        try:
            job = subprocess.run(cmd, stdout=result, timeout=1800)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f'GPU replay unavailable ({type(exc).__name__}), retrying on CPU', file=sys.stderr)
            return False
        if job.returncode or not result.tell():
            print('GPU worker unavailable, retrying on CPU', file=sys.stderr)
            return False
        result.seek(0)
        for row in result:
            sys.stdout.write(row.decode('utf-8'))
        return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', type=Path, required=True)
    ap.add_argument('--config', type=Path, default=Path('runs/supervisor/hybrid_day7.json'),
                    help='Package file with exact model hashes and fixed threshold')
    ap.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'],
                    help='auto and cuda use a guarded GPU worker with CPU fallback')
    ap.add_argument('--gpu-worker', action='store_true', help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not args.session.is_dir():
        ap.error('Recording folder does not exist')
    if not args.gpu_worker and args.device != 'cpu' and gpu_replay(args):
        return
    import torch
    from skyear.hybrid import Hybrid
    torch.set_num_threads(4)
    if args.gpu_worker:
        if not torch.cuda.is_available():
            sys.exit('PyTorch could not initialize CUDA')
        free, total = torch.cuda.mem_get_info()
        if free < 3 * 1024**3 or skip_reason(sample()):
            sys.exit('GPU resources changed during initialization')
        torch.cuda.memory.set_per_process_memory_fraction(min(.35, 2 * 1024**3 / total))
        print('GPU replay with a 2 GiB PyTorch allocation cap', file=sys.stderr)
    config = json.loads(args.config.read_text())
    model = Hybrid(config, device='cuda' if args.gpu_worker else 'cpu')
    for row in model.replay(load_session(args.session)):
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
