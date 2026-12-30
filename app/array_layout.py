"""A single local, immutable-per-run snapshot of installed plate geometry."""
import json
import math
import os
from pathlib import Path
import tempfile

ROOT=Path(__file__).resolve().parent
SAVED=ROOT/'settings'/'array_layout.json'
NAMES=('A8','B2','C9')
FIELDS=('x_m','forward_m','height_m','yaw_deg','tilt_deg','roll_deg')
LABELS=('Right (m)','Forward (m)','Height (m)','Yaw (°)','Tilt (°)','Roll (°)')
COLORS=('#6fc1ff','#f4bd59','#60e0ac')

def factory():
    layout=json.loads((ROOT/'jetson'/'layout.json').read_text())
    return {n:{k:float(layout['arrays'][n].get(k,0.)) for k in FIELDS} for n in NAMES}

def preset_triangle():
    return {
        'A8':dict(x_m=0.0,forward_m=0.5,height_m=1.5,yaw_deg=0.0,tilt_deg=0.0,roll_deg=0.0),
        'B2':dict(x_m=0.433,forward_m=-0.25,height_m=1.5,yaw_deg=120.0,tilt_deg=0.0,roll_deg=0.0),
        'C9':dict(x_m=-0.433,forward_m=-0.25,height_m=1.5,yaw_deg=240.0,tilt_deg=0.0,roll_deg=0.0),
    }

def preset_simulink_rig():
    """Physical 120-degree triangle with C9 facing 0 deg, B2 at 120 deg, A8 at 240 deg (Dec 17 / Simulink stand)."""
    return {
        'C9':dict(x_m=0.0,forward_m=0.52,height_m=1.27,yaw_deg=0.0,tilt_deg=0.0,roll_deg=0.0),
        'B2':dict(x_m=0.45,forward_m=-0.26,height_m=1.27,yaw_deg=120.0,tilt_deg=0.0,roll_deg=0.0),
        'A8':dict(x_m=-0.45,forward_m=-0.26,height_m=1.27,yaw_deg=240.0,tilt_deg=0.0,roll_deg=0.0),
    }

def preset_sector():
    return {
        'A8':dict(x_m=0.0,forward_m=0.0,height_m=1.5,yaw_deg=0.0,tilt_deg=10.0,roll_deg=0.0),
        'B2':dict(x_m=1.0,forward_m=0.0,height_m=1.5,yaw_deg=45.0,tilt_deg=10.0,roll_deg=0.0),
        'C9':dict(x_m=-1.0,forward_m=0.0,height_m=1.5,yaw_deg=315.0,tilt_deg=10.0,roll_deg=0.0),
    }

def values(layout):
    return [layout[n][k] for n in NAMES for k in FIELDS]

def decode(numbers):
    if len(numbers)!=len(NAMES)*len(FIELDS):
        raise ValueError('Expected six measurements per plate.')
    it=iter(numbers)
    result={}
    for n in NAMES:
        plate={}
        for k,label in zip(FIELDS,LABELS):
            v=next(it)
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):
                raise ValueError(f'Enter a finite number for {n} {label}.')
            if k=='height_m' and v<0:
                raise ValueError(f'{n} height must be above or at ground level.')
            if k=='tilt_deg' and abs(v)>90:
                raise ValueError(f'{n} tilt must be between −90° and +90°.')
            if k.endswith('_m') and abs(v)>10000:
                raise ValueError(f'Check the units for {n}. Enter metres from the local origin.')
            if k=='yaw_deg':v=v%360
            if k=='roll_deg':v=(v+180)%360-180
            plate[k]=float(v)
        result[n]=plate
    return result

def load():
    if not SAVED.exists():return factory()
    try:
        return decode(values(json.loads(SAVED.read_text(encoding='utf-8'))))
    except (ValueError,KeyError,TypeError,OSError) as exc:
        raise ValueError('Invalid saved array layout. Save measurements or restore the defaults in Array layout.') from exc

def save(layout):
    payload=json.dumps(decode(values(layout)),indent=2,allow_nan=False)
    SAVED.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=SAVED.parent,delete=False,encoding='utf-8') as f:
        f.write(payload)
    try:
        os.replace(f.name,SAVED)
    finally:
        Path(f.name).unlink(missing_ok=True)

def geometry(layout):
    result=json.loads((ROOT/'jetson'/'layout.json').read_text())
    for n in NAMES:result['arrays'][n].update(layout[n])
    return result

def preview(layout):
    size=max(.5,*(abs(layout[n][k]) for n in NAMES for k in ('x_m','forward_m')))
    scale=118/size
    svg=['<svg viewBox="0 0 430 380" style="width:100%;max-height:390px" role="img" aria-label="Plate positions and facing directions" font-family="monospace" text-anchor="middle">',
         '<rect width="430" height="380" rx="16" fill="#081612"/>',
         '<path d="M215 25V350M26 190H404" stroke="#557766" stroke-dasharray="4 4"/>',
         '<text x="215" y="18" fill="#c5dace">0° · FORWARD</text><text x="404" y="183" fill="#c5dace">90°</text>']
    for i,(n,color) in enumerate(zip(NAMES,COLORS)):
        a=layout[n];x=215+scale*a['x_m'];y=190-scale*a['forward_m']
        ly=-15 if 110<a['yaw_deg']<250 else 23
        svg.append(f'<g transform="translate({x:.2f} {y:.2f})"><g transform="rotate({a["yaw_deg"]})"><path d="M0 0 V-34 M-6 -25 L0 -35 L6 -25" fill="none" stroke="{color}" stroke-width="3"/></g><circle r="7" fill="{color}"/><text y="{ly}" fill="{color}" font-size="14">{n}</text></g>')
    svg.append(f'<text x="215" y="370" fill="#9cbbac">Dashed axes cross at the origin</text></svg>')
    return ''.join(svg)

def message(layout):
    axes=[math.radians(layout[n]['yaw_deg']) for n in NAMES]
    note=' · '.join(f"{n} {layout[n]['yaw_deg']:g}°" for n in NAMES)
    if max(abs(math.sin(a-b)) for a in axes for b in axes)<.15:
        note+='  \nNearly parallel faces can cause front/back ambiguity.'
    if layout!=factory():
        note+='  \nCustom layout uses the mathematical bearing estimator. The original DSP profile is calibrated for the factory layout only.'
    return note

def editor(gr):
    try:
        layout=load()
        status='Saved layout · '+message(layout)
    except ValueError as exc:
        layout=factory()
        status=str(exc)
    with gr.Tab('ARRAY LAYOUT') as tab:
        gr.Markdown('### Plate positions and orientation\nChoose a fixed forward direction as **0°**. Measure each centre from the same origin. Facing forward, right and forward are positive. Height is above ground.')
        with gr.Row():
            with gr.Column(scale=2):
                controls=[]
                for name in NAMES:
                    gr.Markdown('**'+name+'**')
                    with gr.Row():
                        for key,label in zip(FIELDS,LABELS):
                            controls.append(gr.Number(label=label,value=layout[name][key],min_width=95,scale=1))
                gr.Markdown('Yaw is clockwise from forward. Tilt is positive upward. Positive roll lowers the right edge as seen from behind the plate. Use 0° roll for upright boards. The factory reference faces A8.')
                with gr.Row():
                    show=gr.Button('Preview layout')
                    apply=gr.Button('Save for next run',variant='primary')
                    restore=gr.Button('Load factory values')
                with gr.Row():
                    sim_btn=gr.Button('Preset: C9=0° / B2=120° / A8=240° (Simulink rig)')
                    tri_btn=gr.Button('Preset: 120° triangle (A8=0°)')
                    sec_btn=gr.Button('Preset: Forward sector (±45°)')
            with gr.Column(scale=1):
                diagram=gr.HTML(preview(layout))
                note=gr.Markdown(status)
        gr.Markdown('Arrows show facing directions. Save, then stop and restart capture to use the new layout. The SkyEar 8 presets use the saved layout for live audio and packet replay. Orientation controls the far-field bearing. Plate positions document the installation. Independent plate clocks prevent measuring range from spacing alone.')
        def update(commit,*numbers):
            try:
                current=decode(numbers)
                if commit:save(current)
            except (ValueError,OSError) as exc:
                raise gr.Error(str(exc)) from exc
            return preview(current),('Saved for next run · ' if commit else 'Preview only · ')+message(current)
        def defaults():
            x=factory()
            return [*values(x),preview(x),'Factory preview. Save to restore this layout.']
        def load_preset(fn,label):
            x=fn()
            return [*values(x),preview(x),f'{label} preview · '+message(x)+'  \nPress **Save for next run** to apply.']
        def refresh():
            try:
                x=load()
                return [*values(x),preview(x),'Saved layout · '+message(x)]
            except ValueError as exc:
                x=factory()
                return [*values(x),preview(x),str(exc)]
        tab.select(refresh,None,[*controls,diagram,note],queue=False)
        show.click(lambda *v:update(False,*v),controls,[diagram,note],queue=False)
        apply.click(lambda *v:update(True,*v),controls,[diagram,note],queue=False)
        restore.click(defaults,None,[*controls,diagram,note],queue=False)
        sim_btn.click(lambda:load_preset(preset_simulink_rig,'Simulink rig (C9=0°, B2=120°, A8=240°)'),None,[*controls,diagram,note],queue=False)
        tri_btn.click(lambda:load_preset(preset_triangle,'120° triangle (A8=0°)'),None,[*controls,diagram,note],queue=False)
        sec_btn.click(lambda:load_preset(preset_sector,'Forward sector'),None,[*controls,diagram,note],queue=False)
