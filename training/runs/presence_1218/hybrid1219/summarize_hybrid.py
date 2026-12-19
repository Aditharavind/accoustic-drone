import json
from pathlib import Path
from acoustics import Review
import numpy as np
def read(fn):
    return [json.loads(line) for line in Path(fn).read_text().splitlines() if 'proc_ms' in line]
for f in sorted(list(Path('metrics').glob('*.jsonl'))+list(Path('final_controls').glob('*.jsonl'))):
    rows=read(f)
    if not rows:continue
    usable=[r for r in rows if r['drone_present'] is not None]
    alert=[r for r in usable if r['drone_present']]
    bearings=[r for r in usable if r['spatial_valid']]
    review=Review()
    for r in rows:
        if r['state']=='BLIND':assert not r['spatial_valid'] and r['drone_present'] is None
        assert r['drone_present']==r['baseline_present']
        review.update(r)
    cues=[r for r in usable if r.get('acoustic_review')]
    print(str(f),len(usable),len(alert),len(cues),len(bearings),sum(r['check_traffic'] for r in rows),cues[0]['t_s'] if cues else '-')
    if f.stem=='0001_':
        print('10m planned front | median absolute deviation in degrees from straight ahead',np.median([abs((r['azimuth_deg']+180)%360-180) for r in bearings]),'and horizontal', np.median([abs(r['elevation_deg']) for r in bearings]))
    assert not any(r.get('acoustic_review') and (r['drone_present'] or r['state']!='OK') for r in rows)
