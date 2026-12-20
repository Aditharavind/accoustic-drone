"""SkyEar angular estimates use the physical array layout, never the observer labels."""
import json
from pathlib import Path
import sys
import numpy as np
from math_engine import EngineConfig, MathematicalDroneEngine

BASE = Path(__file__).resolve().parent/'jetson'
BOARDS = ('A8','B2','C9')

def array_geometry(temperature=32.,installation=None):
    if str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))
    from line_core import mic_positions, speed_of_sound
    from line_pipeline import load_mic_layout
    import array_layout
    layout=array_layout.geometry(installation or array_layout.factory())
    local, _ = load_mic_layout()
    positions = {}
    for name in BOARDS:
        roll=np.deg2rad(layout['arrays'][name]['roll_deg'])
        # Local row vectors, right and up, rotated clockwise when seen from behind.
        axes=np.array([[np.cos(roll),-np.sin(roll)],[np.sin(roll),np.cos(roll)]])
        xyz = mic_positions(layout, name, local @ axes)
        # Engine convention X forward, Y right. All azimuths relative to the configured forward axis.
        positions[name] = (xyz-xyz.mean(0))[:,[1,0,2]]
    return positions, speed_of_sound(temperature)

def make_engine(names, temperature=32.,layout=None):
    xyz, speed = array_geometry(temperature,layout)
    return MathematicalDroneEngine(EngineConfig(
        mic_positions=np.vstack([xyz[n] for n in names]), sample_rate=16000,
        frame_samples=4000, array_channels=128*len(names), plate_channels=128,
        active_band_hz=(60.,5200.), beamform_band_hz=(350.,4400.),
        speed_of_sound_m_s=speed, elevation_bounds_deg=(-20.,90.),
        azimuth_step_deg=10., elevation_step_deg=10., harmonic_score_scale=.85,
        rpm_history_frames=5))

class SoundDirection:
    """Fresh, repeated, multi-plate acoustic evidence. No estimate of distance."""
    def __init__(self, temperature=32., layout=None):
        self.layout=layout
        self.temperature = temperature
        self.names = ()
        self.end = None
        self.vector = None

    def process(self, blocks, end):
        names = tuple(k for k in BOARDS if k in blocks)
        if len(names) < 2:
            raise ValueError('Two working arrays are required')
        if names != self.names:
            self.engine = make_engine(names, self.temperature,self.layout)
            self.names = names
            self.end = None
        if self.end != end - .5:
            self.engine.reset()
            self.vector = None
        self.end = None
        x = np.vstack([blocks[n][-4000:].T for n in names])
        q = self.engine.process_frame(x)
        self.end = end
        diag = q.diagnostics
        result = dict(math_score=round(q.math_prob, 3), math_diagnostics=diag,
                      tone_hz=round(q.fundamental_bpf_hz,1) or None,
                      direction_status='AMBIGUOUS', direction_boards=list(names))
        if not q.spatial_valid:
            self.vector = None
            return result
        a, e = np.deg2rad([q.azimuth_deg, q.elevation_deg])
        v = np.array([np.cos(a)*np.cos(e), np.sin(a)*np.cos(e), np.sin(e)])
        if self.vector is None or v@self.vector < np.cos(np.deg2rad(24.)):
            self.vector = v
            result['direction_status'] = 'ACQUIRING'
            return result
        # Vector smoothing is continuous across the 359° / 0° seam.
        v = .65*v + .35*self.vector
        self.vector = v/np.linalg.norm(v)
        result.update(direction_status='SOUND', spatial_valid=True,
                      azimuth_deg=round(float(np.degrees(np.arctan2(v[1], v[0]))),1)%360.,
                      elevation_deg=round(float(np.degrees(np.arctan2(v[2],np.hypot(*v[:2])))),1))
        return result
