import json, numpy as np
from collections import Counter
from pathlib import Path
path=Path('runs/sky8v2'); summary={}; seen=set(); source_seeds={}; collisions=[]
for part in ('train','val','test'):
    rows=[]
    for f in sorted(f for folder in ("scenes","hard","motor") for f in (path/folder).glob(part+'_*.npz')):
        with np.load(f,allow_pickle=False) as z:
            rows.extend(json.loads(str(z['meta'])))
    assert len(rows)==(32000 if part=='train' else 3200)
    bins=Counter((m['kind'], min(45,int(m['temperature_c']//5)*5)) for m in rows)
    assert len(bins)==80 and len(set(bins.values()))==1
    for m in rows:
        assert m['seed'] not in seen
        seen.add(m['seed'])
        for s in m['rotors']:
            if 'seed' in s:
                if s['seed'] in source_seeds and source_seeds[s['seed']]!=part:collisions.append([part,source_seeds[s['seed']]])
                source_seeds[s['seed']]=part
    summary[part]=dict(groups=len(rows),variants=len(rows)*3,per_temp_and_kind=min(bins.values()),
                         motors=sum("stationary_motor" in m["noise"] for m in rows),
                         multi=sum(len(m['rotors'])>1 for m in rows),
                         recorded=sum('recording' in m['rotors'][0] for m in rows),
                         phone=sum(any(s.startswith('phone:') for s in m['noise']) for m in rows),
                         min_temp=min(m['temperature_c'] for m in rows),max_temp=max(m['temperature_c'] for m in rows))
print(json.dumps(summary));print('rotor seed overlaps',collisions)
(path/'full_audit.json').write_text(json.dumps(dict(summary=summary,overlaps=collisions),indent=2))
