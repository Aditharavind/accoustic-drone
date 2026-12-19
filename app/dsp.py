"""Optional original Jetson detector. Report only fresh evidence from confirmed tracks."""
import json
from pathlib import Path
import sys
import numpy as np

class OriginalDSP:
    def __init__(self, temperature=32.):
        base = Path(__file__).resolve().parent / 'jetson'
        if str(base) not in sys.path:
            sys.path.insert(0,str(base))
        from line_pipeline import LinePipeline
        from line_core import Tracker3D
        self.tracker_type = Tracker3D
        layout = json.loads((base/'layout.json').read_text())
        layout['temp_c'] = temperature
        p = self.pipe = LinePipeline(layout, 'fast')
        p.el_gate = -10.
        bg = base/'bg_models/frontyard_fast_20261204_1715.npz'
        if not p.load_bg(str(bg)) or p.bg_meta['layout_key'] != p.layout_key() or not p.clf.ok:
            raise ValueError('Missing or mismatched original detector profile')
        with np.load(bg) as model:
            for n in p.names:
                for key in ('_mu','_sd'):
                    if model[n+key].shape != (p.nf0,):
                        raise ValueError('Background profile mismatch')
        self.reset()

    def reset(self):
        p = self.pipe
        p.reset()
        self.tracker = self.tracker_type(confirm=max(3,p.confirm),hold_s=1.,hop_s=p.hop_s,strong=2.*p.threshold)
        self.end = None

    def process(self, blocks, end):
        p = self.pipe
        if self.end != end-.5:
            self.reset()
        self.end = None
        best = None
        match = {}
        for start,t in ((0,end-.25),(4000,end)):
            frames = {n:blocks[n][start:start+8000].astype('f') for n in p.names}
            res = p.process(frames,t,focus=self.tracker.focus(t))
            for tr in self.tracker.update(res['targets'],t):
                if tr.confirmed and not tr.miss and tr.p_drone is not None and np.isfinite(tr.p_drone):
                    if best is None or tr.p_drone >= best:
                        from line_core import vec_to_be
                        best = float(tr.p_drone)
                        az, el = vec_to_be(tr.u)
                        match = dict(dsp_azimuth=round(az,1)%360, dsp_elevation=round(el,1),
                                     dsp_tone_hz=round(float(tr.f0),1))
        self.end = end
        return dict(dsp_status='POSSIBLE' if best is not None and best>=.5 else 'CLEAR',
                    dsp_score=round(best,4) if best is not None else None, **match)
