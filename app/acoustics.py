"""Bounded acoustic analysis alongside the frozen SkyEar presence model."""
from concurrent.futures import ThreadPoolExecutor, wait
import logging
import math
import time

def empty(status='UNAVAILABLE'):
    return dict(direction_status=status, spatial_valid=False, azimuth_deg=None, elevation_deg=None,
                distance_m=None, math_score=None, tone_hz=None, dsp_status=status, dsp_score=None,
                acoustic_agreement=False)

def agree(row):
    if not row['spatial_valid'] or row['dsp_status']!='POSSIBLE':
        return False
    az = abs((row['azimuth_deg']-row['dsp_azimuth']+180)%360-180)
    a, b = map(math.radians,(row['elevation_deg'],row['dsp_elevation']))
    dot = math.sin(a)*math.sin(b)+math.cos(a)*math.cos(b)*math.cos(math.radians(az))
    ratio = row['tone_hz']/max(row['dsp_tone_hz'],1.)
    return dot >= math.cos(math.radians(18)) and any(abs(ratio/k-1.)<.08 for k in (.5,1,2))

class AcousticAnalysis:
    def __init__(self, temperature=32., layout=None):
        self.temperature = temperature
        self.pool = ThreadPoolExecutor(2, thread_name_prefix='acoustic')
        self.tasks = {}
        self.engines = {}
        self.disabled = set()
        # An unavailable optional component cannot prevent presence inference.
        try:
            from sound_direction import SoundDirection
            self.engines['direction'] = SoundDirection(temperature,layout)
        except Exception:
            logging.exception('Direction engine unavailable')
        import array_layout
        self.custom=layout is not None and layout!=array_layout.factory()
        if self.custom:
            return
        try:
            from dsp import OriginalDSP
            self.engines['dsp'] = OriginalDSP(temperature)
        except Exception:
            logging.exception('Original DSP unavailable')

    def start(self, boards, stats, end):
        blocks = {b.name:b.latest(12000) for b in boards
                  if stats[b.name]['status']=='OK' and stats[b.name]['dead_mics']<=8}
        self.current = {}
        self.values = empty('NEED_ARRAYS')
        for key, count in [('direction',2),('dsp',3)]:
            if key=='dsp' and self.custom:
                self.values['dsp_status']='CUSTOM_LAYOUT'
                continue
            if len(blocks)<count:
                continue
            if key not in self.engines or key in self.disabled:
                self.values[key+'_status']='ERROR'
                continue
            if key in self.tasks and not self.tasks[key].done():
                self.values[key+'_status']='BUSY'
                continue
            self.current[key]=self.tasks[key]=self.pool.submit(self.engines[key].process, blocks, end)

    def finish(self, deadline=None):
        if self.current:
            wait(self.current.values(), timeout=None if deadline is None else max(0,deadline-time.monotonic()))
        for key, future in self.current.items():
            if not future.done():
                self.values[key+'_status']='TIMEOUT'
                continue
            try:
                self.values.update(future.result())
            except Exception:
                logging.exception('%s disabled for this run',key)
                self.disabled.add(key)
                self.values[key+'_status']='ERROR'
        self.values['acoustic_agreement'] = agree(self.values)
        return self.values

class Review:
    """An amber, non-alarming cue when two independent algorithms concur."""
    def __init__(self):
        self.run = 0
        self.previous = None
        self.low_azimuth = None
        self.steady = []

    def update(self, row):
        # A low, coherent source can be an engine or a low aircraft. Warn the
        # operator without vetoing a valid neural alert or modifying its history.
        low = (row['state']=='OK' and row['spatial_valid'] and row['dsp_status']=='CLEAR'
               and row['elevation_deg'] <= 3 and row['math_diagnostics']['spatial_coherence'] >= .75)
        row['check_traffic'] = bool(low and row['drone_present'] and self.low_azimuth is not None
                and abs((row['azimuth_deg']-self.low_azimuth+180)%360-180)<15)
        self.low_azimuth = row['azimuth_deg'] if low else None
        # Persistent low bearings can belong to a generator or a hovering drone.
        # This independent advisory never suppresses a detection.
        low_now=row['spatial_valid'] and abs(row['elevation_deg'])<=6
        if row['state']!='OK' or (row['spatial_valid'] and not low_now):
            self.steady.clear()
        else:
            # A missing angle ages evidence by one step. Never display a stale marker.
            self.steady.append(row['azimuth_deg'] if low_now else None)
            self.steady=self.steady[-12:]
        row['steady_low_bearing']=bool(low_now and sum(
            a is not None and abs((a-row['azimuth_deg']+180)%360-180)<=12
            for a in self.steady)>=7)
        candidate = (row['state']=='OK' and row['drone_present'] is False
                     and not row.get('traffic_suppressed') and not row.get('traffic_veto')
                     and row.get('acoustic_agreement')
                     and row['dsp_score'] >= .95 and row['math_diagnostics']['supporting_plates'] >= 2)
        if not candidate:
            self.run = 0
            self.previous = None
        else:
            self.run = self.run+1 if self.previous is not None and abs(
                (row['azimuth_deg']-self.previous[0]+180)%360-180) <= 18 and abs(
                row['dsp_tone_hz']/max(self.previous[1],1.)-1) <= .10 else 1
            self.previous = (row['azimuth_deg'],row['dsp_tone_hz'])
        row['acoustic_review'] = self.run >= 4


class Climate:
    # Only one asynchronous rebuild at a time, even if the slider moves repeatedly.
    def __init__(self, temperature,layout=None):
        self.layout=layout
        self.target = temperature
        self.active = AcousticAnalysis(temperature,layout)
        self.builder = ThreadPoolExecutor(1, thread_name_prefix='temperature')
        self.pending = None
        self.epoch = 0

    @staticmethod
    def retire(previous):
        previous.pool.shutdown(wait=True)
        dsp = previous.engines.get("dsp")
        if dsp is not None:
            dsp.pipe.pool.shutdown(wait=True)

    def current(self):
        if self.pending is not None and self.pending.done():
            updated = self.pending.result()
            self.pending = None
            old, self.active = self.active, updated
            self.epoch += 1
            self.builder.submit(self.retire, old)
        if self.active.temperature != self.target and self.pending is None:
            self.pending = self.builder.submit(AcousticAnalysis, self.target,self.layout)
        # Never publish a bearing calculated with the previous setting.
        return self.active if self.active.temperature == self.target else None
