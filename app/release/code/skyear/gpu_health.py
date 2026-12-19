"""Read one NVIDIA device's telemetry without creating a CUDA context."""
import os
import subprocess

FIELDS = ('temperature.gpu', 'temperature.gpu.tlimit', 'memory.free', 'memory.total',
          'utilization.gpu', 'clocks_event_reasons.hw_thermal_slowdown',
          'clocks_event_reasons.sw_thermal_slowdown')


def sample():
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0].strip()
    if device in ('', '-1'):
        return dict(error='CUDA disabled')
    try:
        row = subprocess.run(['nvidia-smi', '-i', device, '--query-gpu='+','.join(FIELDS),
                              '--format=csv,noheader,nounits'], capture_output=True, text=True,
                             timeout=4, check=True).stdout.strip()
        temp, margin, free, total, util, hw, sw = [v.strip() for v in row.split(',')]
        return dict(temp_c=int(temp), margin_c=None if 'N/A' in margin else int(margin),
                    free_mib=int(free), total_mib=int(total), busy_pct=int(util),
                    throttled=hw == 'Active' or sw == 'Active')
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(error=f'GPU telemetry unavailable ({type(exc).__name__})')


def skip_reason(gpu):
    """Conservative admission limits for optional replay on shared machines."""
    if 'error' in gpu:
        return gpu['error']
    if gpu['throttled'] or gpu['temp_c'] >= 80 or (gpu['margin_c'] is not None and gpu['margin_c'] < 8):
        return 'limited thermal headroom'
    if gpu['free_mib'] < max(4096, gpu['total_mib'] * .2):
        return 'limited GPU memory'
    if gpu['busy_pct'] >= 75:
        return 'GPU busy'
    return None
