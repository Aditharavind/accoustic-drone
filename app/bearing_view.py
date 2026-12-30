"""Inline instrument display for the live SkyEar panel."""
from functools import lru_cache
import html
import math

CSS = """
.sky-bearing{display:grid;grid-template-columns:minmax(0,1.85fr) minmax(190px,1fr);align-items:center;gap:clamp(8px,1.4vw,24px);margin:0 0 14px;
padding:6px 16px 6px 6px;background:radial-gradient(ellipse at 27% 52%,#10241e 0%,#0b1613 55%,#0a1210 100%);border:1px solid #294138;border-radius:10px;color:#c9dfd3}
.sky-bearing .sky-dial{width:100%;max-width:540px;max-height:clamp(360px,48vh,530px);margin:auto;display:block}
.sky-instruments{display:flex;flex-direction:column;gap:7px;min-width:0}
.sky-instruments .sky-overline{font:600 12px/1.25 ui-monospace,monospace;color:#abc6b9;letter-spacing:.1em}
.sky-instruments .sky-reading{display:block;color:var(--beam);font:600 clamp(34px,3.6vw,60px)/1.05 ui-monospace,monospace;letter-spacing:-.055em;font-variant-numeric:tabular-nums;margin:2px 0}
.sky-instruments .sky-rule{border-top:1px solid #294038;padding-top:10px}
.sky-instruments .sky-description{font:500 13px/1.4 Inter,sans-serif;color:#c4d7cd}
.sky-instruments .sky-tag{display:flex;gap:6px;align-items:center;font:600 12px/1.35 ui-monospace,monospace;color:var(--beam)}
.sky-instruments .sky-tag::before{content:'';width:7px;height:7px;border-radius:100%;background:var(--beam)}
.sky-instruments .sky-detail{display:flex;gap:8px;justify-content:space-between;align-items:center;font:500 12px/1.4 ui-monospace,monospace;color:#a6bdaf}
.sky-instruments .sky-detail b{font-weight:600;color:#e0ede7}
.sky-instruments .sky-gauge{display:block;width:100%;margin-top:3px}
.sky-angle-expired{display:none}
.sky-stale .sky-bearing{display:none}
.sky-stale .sky-angle-expired{display:block;color:#e4b05a;font:600 15px/1.5 ui-monospace,monospace;padding:22px 10px;text-align:center}
@media(max-width:1060px) and (min-width:901px){.sky-bearing{grid-template-columns:minmax(0,1.6fr) minmax(165px,1fr);gap:4px;padding:4px}}
@media(max-width:590px){.sky-bearing{grid-template-columns:1fr;padding:6px 12px 12px;gap:7px}
.sky-instruments{display:grid;grid-template-columns:1fr 1fr;gap:8px}.sky-instruments .sky-tag,.sky-instruments .sky-description,.sky-instruments .sky-meta{grid-column:1/-1}
.sky-instruments .sky-rule{border:0;padding:0}.sky-instruments .sky-detail{justify-content:flex-start}}
"""

def point(angle, radius):
    a = math.radians(angle)
    return f'{218+radius*math.sin(a):.1f} {218-radius*math.cos(a):.1f}'

@lru_cache(maxsize=1)
def dial(headings=(0,115,238)):
    pieces = ['<circle cx="218" cy="218" r="171" fill="#081612" stroke="#557766" stroke-width="1.4"/>']
    for r in (42,85,128,159):
        pieces.append(f'<circle cx="218" cy="218" r="{r}" fill="none" stroke="#254138"/>')
    ticks=[]
    for angle in range(0,360,5):
        if angle%30==0:
            major = angle%90==0
            x,y=point(angle,196).split()
            pieces.append(f'<path d="M218 218 L{point(angle,171)}" stroke="#36594c" stroke-dasharray="3 4"/>')
            pieces.append(f'<text x="{x}" y="{y}" dy=".34em" fill="{"#d6ede1" if major else "#93b9a8"}" font-size="{16 if major else 13}" font-weight="600">{angle}°</text>')
        ticks.append(f'M{point(angle,171)} L{point(angle,159 if angle%30==0 else 164 if angle%10==0 else 167)}')
    pieces.append(f'<path d="{" ".join(ticks)}" stroke="#729788" stroke-width="1.5"/>')
    for i,(board,angle) in enumerate(zip(('A8','B2','C9'),headings)):
        close=any(abs((a-angle+180)%360-180)<14 for j,a in enumerate(headings) if i!=j)
        x,y=point(angle,143-19*i if close else 143).split()
        pieces.append(f'<text x="{x}" y="{y}" dy=".32em" fill="#86b8a1" font-size="13" font-weight="600">{board}</text>')
    return ''.join(pieces)

def elevation_gauge(el):
    def x(v):
        return 16+(v+15)*1.93
    lines=['<svg class="sky-gauge" viewBox="0 0 235 38" aria-hidden="true" fill="none">',
           '<path d="M16 10 H219" stroke="#547565" stroke-width="2"/>']
    for n in (-15,0,30,60,90):
        lines.append(f'<path d="M{x(n)} 6 v9" stroke="#7b9c8c"/><text x="{x(n)}" y="30" fill="#a4c2b5" text-anchor="middle" font-size="11">{n}°</text>')
    if el is not None:
        lines.append(f'<path d="M{x(0)} 10 H{x(el)}" stroke="var(--beam)" stroke-width="3"/><circle cx="{x(el)}" cy="10" r="5.5" fill="var(--beam)"/>')
    return ''.join(lines)+'</svg>'

_LAST_LOCK = {"t": None, "az": None, "el": None}
_HOLD_S = 3.5

def degrees(r):
    if r and r.get('spatial_valid') and r.get('drone_present') is not None:
        a, e = r.get('azimuth_deg'),r.get('elevation_deg')
        if a is not None and e is not None and math.isfinite(a) and math.isfinite(e):
            return f'{round(a)%360:03d}°', f'{round(e):+d}°'
    return '—', '—'

def bpf_panel(row):
    tracks=row.get('bpf_tracks') or []
    state=row.get('bpf_status')
    message={'READY':'No clear pattern','TIMEOUT':'Late frame','UNAVAILABLE':'Needs clean audio',
             'BUSY':'Busy','ERROR':'Offline','OFF':'Off'}.get(state,'Waiting')
    selected=row.get('preset')=='SkyEar 8 BPF'
    mode='ALARM INPUT' if selected and row.get('bpf_present') is not None else 'FALLBACK' if selected and row else 'MONITOR'
    body=[]
    for i,r in enumerate(tracks[:2]):
        pitch=float(r['hz'])
        bars=''.join(f'<rect x="{j*8}" y="{22-20*float(v):.2f}" width="5" height="{20*float(v):.2f}" rx="1"/>'
                     for j,v in enumerate(r['signature']))
        # Continuous runs only. Break the curve at missing support.
        pen='M'
        points=[]
        for j,hz in enumerate(r['path_hz']):
            if hz is None:
                pen='M'
                continue
            offset=max(-10,min(10,(hz-pitch)/max(2.,r['span_hz']/10.)))
            points.append(f'{pen}{j*5+1} {12-offset:.1f}')
            pen='L'
        line=' '.join(points)
        color=('#6cdbca','#eab768')[i]
        body.append(f'<div class="sky-bpf-line"><b>{pitch:g} Hz</b>'
                    f'<svg viewBox="0 0 72 24" aria-label="Pitch over two seconds"><path d="{line}" fill="none" stroke="{color}" stroke-width="2"/></svg>'
                    f'<svg viewBox="0 0 64 24" fill="{color}" aria-label="Harmonics one to eight">{bars}</svg></div>'
                    f'<div class="sky-bpf-foot">Span {r["span_hz"]:g} Hz · {r["orders"]} orders · {r["frames"]}/15 frames</div>')
    if body:
        body.append('<div class="sky-bpf-foot">Machinery can produce these patterns.</div>')
    inner=''.join(body) if body else f'<div class="sky-bpf-foot">{message}</div>'
    return ('<div class="sky-bpf sky-rule" data-bpf title="Blade-pass frequency candidates. Lines show pitch and bars show eight harmonics. Motors can produce these patterns. Bearings refer to the dominant sound.">'
            f'<div class="sky-detail"><b>BPF TRACKS</b><span>{mode}</span></div>{inner}</div>')


def radar(row):
    r = row or {}
    import array_layout
    installation=r.get('array_layout')
    if not installation:
        try:installation=array_layout.load()
        except ValueError:installation=array_layout.factory()
    headings=tuple(installation[n]['yaw_deg'] for n in array_layout.NAMES)
    az,el = degrees(r)
    valid = az!='—'
    t_now = r.get('t_s')
    held = False
    if not row or t_now is None or (_LAST_LOCK['t'] is not None and t_now < _LAST_LOCK['t']):
        _LAST_LOCK.update(t=None, az=None, el=None)
    if valid:
        _LAST_LOCK.update(t=t_now, az=r['azimuth_deg'], el=r['elevation_deg'])
    elif _LAST_LOCK['t'] is not None and t_now is not None and 0.0 <= (t_now - _LAST_LOCK['t']) <= _HOLD_S:
        az = f"{round(_LAST_LOCK['az'])%360:03d}°"
        el = f"{round(_LAST_LOCK['el']):+d}°"
        valid = True
        held = True
    status = r.get('direction_status','UNAVAILABLE') if row else 'IDLE'
    marker=''
    beam = '#85a99a'
    level = None
    label = {'RETUNING':'UPDATING TEMPERATURE','IDLE':'STANDBY','ACQUIRING':'CHECKING ANGLE','NEED_ARRAYS':'NEED 2 CLEAN ARRAYS',
             'AMBIGUOUS':'NO STABLE BEARING','BUSY':'PROCESSOR BUSY','TIMEOUT':'ANGLE EXPIRED',
             'ERROR':'DIRECTION OFFLINE','REDUCED_DEMO':'9-CHANNEL DEMO','DEGRADED':'REDUCED COVERAGE'}.get(status,'NO FRESH SIGNAL')
    detail='Azimuth starts at the saved forward direction and increases clockwise. Elevation is relative to the horizon.'
    if status=='REDUCED_DEMO':
        detail='Select Angle check to test the full array geometry.'
    if valid:
        angle = _LAST_LOCK['az'] if held else r['azimuth_deg']
        level = _LAST_LOCK['el'] if held else r['elevation_deg']
        matched = r.get('acoustic_agreement') and not held
        if held:
            label = 'BEARING COASTING'
            detail = f"Holding last locked track ({t_now - _LAST_LOCK['t']:.1f}s ago) across brief dropout."
            beam = '#7ab8ab'
        else:
            label = 'BOTH METHODS AGREE' if matched else 'SOUND DIRECTION'
            detail = 'Clockwise from the saved forward direction. The loudest tone may come from another source.'
            if matched:
                detail='Both methods agree on pitch and direction. Verify the source.'
            if r.get('steady_low_bearing'):
                label='REPEATED LOW BEARING'
                detail='Check for a generator or another steady source. Bearing may differ from drone direction.'
            beam = '#ffcb79' if matched else '#67ddcf'
        marker = (f'<g transform="rotate({angle:.2f} 218 218)">'
                  '<path d="M218 218 L195 49 A171 171 0 0 1 241 49 Z" fill="var(--beam)" opacity=".13"/>'
                  '<path d="M218 218 V46" stroke="var(--beam)" stroke-width="2.6"/>'
                  '<circle cx="218" cy="104" r="14" stroke="var(--beam)" stroke-width="1.6" fill="#071916"/>'
                  '<circle cx="218" cy="104" r="7" fill="var(--beam)"/></g>')
    tone = f"{r['tone_hz']:.0f} Hz" if r.get('tone_hz') else '—'
    dsp = {'CUSTOM_LAYOUT':'Factory only','POSSIBLE':'Candidate','CLEAR':'No match','NEED_ARRAYS':'Needs 3 arrays',
           'ERROR':'Offline','BUSY':'Busy','TIMEOUT':'Timed out'}.get(r.get('dsp_status'),'—')
    score = f"{r['math_score']:.2f}" if r.get('math_score') is not None else '—'
    temp = r.get("temperature_c")
    temperature = f"{temp:g} °C · {r['sound_speed_m_s']:.1f} m/s" if temp is not None else "—"
    w = r.get("whine_status")
    value = r.get("whine_score")
    if value is not None:
        state = {"LOW":"Below threshold","BRIEF":"Brief tone","PERSISTENT":"Sustained tone"}.get(w,"")
        whine = state
    else:
        whine = {"DISABLED":"Off","ERROR":"Offline","DEGRADED":"Poor signal"}.get(w,"—")
    hybrid={"READY":"Active","ERROR":"Offline","OFF":"Off","WAITING":"Waiting"}.get(r.get("hybrid_status"),"—")
    if r.get("additional_detection"):hybrid="Confirmed"
    tick = html.escape(r.get('utc',''),quote=True)
    return f"""<div data-bearing-time="{tick}"><div class="sky-bearing" style="--beam:{beam}">
    <svg class="sky-dial" viewBox="0 0 436 436" role="img" aria-label="Sound azimuth {az}" text-anchor="middle" font-family="monospace">
    {dial(headings)}{marker}<circle cx="218" cy="218" r="7" fill="#132a21" stroke="#afddc5" stroke-width="2"/>
    <circle cx="218" cy="218" r="2.5" fill="#d9f6e1"/></svg>
    <div class="sky-instruments"><div class="sky-tag">{label}</div>
    <div><div class="sky-overline">AZIMUTH</div><span class="sky-reading" data-az>{az}</span></div>
    <div class="sky-rule"><div class="sky-overline">ELEVATION</div><span class="sky-reading" data-el>{el}</span>{elevation_gauge(level)}</div>
    <div class="sky-meta sky-rule"><div class="sky-detail" data-air>Air <b>{temperature}</b></div><div class="sky-detail">Tone <b>{tone}</b></div><div class="sky-detail">Original DSP <b>{dsp}</b></div>
    <div class="sky-detail" data-whine title="Propeller-like tone. The hybrid model also checks spectral evidence over time.">Whine <b>{whine}</b></div>
    <div class="sky-detail" data-hybrid>Hybrid <b>{hybrid}</b></div>
    <div class="sky-detail" title="Harmonics, pitch stability and coherence. This score is not a probability.">Math score <b>{score}</b></div></div>
    {bpf_panel(r)}
    <div class="sky-description">{detail}</div></div></div>
    <div class="sky-angle-expired">Direction unavailable · waiting for fresh audio</div></div>"""

CSS += """
#sky-setup{padding:6px 10px!important;overflow:visible!important}
#sky-setup .sk-setup-card{gap:0!important}
#sky-setup .sk-setup-card .block:not(.html-container){padding:3px 5px!important}
.sk-main-grid .sk-arr-grid{margin-top:0}
.sk-main-grid .sky-bearing{margin-bottom:8px}
.sk-main-grid .sk8-strip{height:26px;margin:5px 0}
#sky-instrument-column .sk-h{padding-right:0}
#sky-control-column .sk8-message b{font-size:clamp(21px,1.95vw,32px)}
@media(min-width:901px){
 .sk-main-grid #sky-instrument-column{min-width:0!important}
 .sk-main-grid #sky-control-column{min-width:350px!important}
}
@media(max-width:900px){
 .sk-main-grid #sky-control-column{display:contents!important}
 #sky-control-column>.sk-panel:first-child{order:-2}
 #sky-instrument-column{order:-1}
 .sk-main-grid #sky-instrument-column,.sk-main-grid #sky-control-column>.sk-panel{min-width:0!important;width:100%!important}
}
"""

CSS += """
.sky-instruments .sky-bpf{grid-column:1/-1;padding-top:6px}
.sky-bpf .sky-detail span{font-size:10px;letter-spacing:.03em}
.sky-bpf-line{display:grid;grid-template-columns:auto minmax(32px,1fr) minmax(32px,.85fr);gap:8px;align-items:center;font:600 13px monospace;color:#def7ee}
.sky-bpf-line svg{height:25px;width:100%}
.sky-bpf-foot{font:500 11px/1.45 monospace;color:#abc6b9}
"""
