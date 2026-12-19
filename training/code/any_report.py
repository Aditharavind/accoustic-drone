"""Make a compact report. A paired alert requires no alarm on the matching negative control."""
import json
from pathlib import Path
out=Path('runs/any_drone')
d=json.loads((out/'metrics.json').read_text())
s=d['range']['summary']
summary=dict(field=d['field'],range=s,stress={})
for k in (10,0,-10,'esc50'):
    g=[r for r in d['stress'] if ('esc50' if r['id']>=1000 else r['db'])==k]
    summary['stress'][str(k)]=dict(total=len(g),**{m:sum(r[m]['alert'] for r in g) for m in ('clean','combined')})
(out/'summary.json').write_text(json.dumps(summary,indent=2))
table=[]
for noisy in (False,True):
    row=next(v for v in s if not v['count'] and v['noisy']==noisy)
    label='Extra sound and wind' if noisy else 'Recorded background'
    table.append(f"### {label}\n")
    table.append(f"The combined detector alerted on {row['combined']}/24 matching background-only clips.\n")
    table.append('| Sources | Assumed level at 10 m | 100 m | 200 m | 350 m | 500 m |')
    table.append('|---|---|---|---|---|---|')
    for count in (1,3):
        for level in (10,20,30):
            values=[r for r in s if r['count']==count and r['reference_db']==level and r['noisy']==noisy]
            assert [r['meters'] for r in values]==[100,200,350,500]
            table.append(f'| {count} | +{level} dB | '+' | '.join(f"{v['combined_new']}/24" for v in values)+' |')
    table.append('')
doc=(out/'notes.md').read_text().replace('RANGE_TABLE','\n'.join(table))
Path('reports/ANY_DRONE.md').write_text(doc)
