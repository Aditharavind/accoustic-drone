from pathlib import Path
import json
d=Path('runs/sky8v2')
out={}
for k in ('candidate','candidate_b','candidate_c'):
    q=d/k
    data=json.loads((q/'evaluation.json').read_text())
    a=json.loads((q/'recorded.json').read_text())
    scores=json.loads((q/'sequence.json').read_text())
    test=[data[s]['overall'] for s in ('test','new_test') if s in data]
    f=[s for s in a if s['scene']=='drone']
    neg=[s for s in a if s['scene']=='background' and not s['name'].startswith('R001')]
    out[k]=dict(epoch=data['model']['epoch'],threshold=data['model']['threshold'],
        trained=data['training_groups'],n=sum(s['groups'] for s in test),
        false=sum(s['false'] for s in test),credited=[sum(s[level]['credited'] for s in test) for level in ('faint','louder')],
        field=sum(r['persistent']>0 for r in f),miss=[s['name'] for s in f if not s['persistent']],
        bg=sum(r['persistent'] for r in neg),bn=sum(r['windows'] for r in neg),
        gen=scores['R001b'],seq=scores['all'])
print(json.dumps(out,indent=1))
(d/'comparison.json').write_text(json.dumps(out,indent=2))
