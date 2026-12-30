"""Compare simultaneous Hybrid, Field and BPF alerts by observer mark. No raw audio needed."""
import argparse
from itertools import groupby
import json
from pathlib import Path

def intervals(records):
    def key(r):
        mark=r.get('observer') or {}
        return mark.get('label','unknown'),mark.get('distance_m'),mark.get('marked_at')
    for (label,metres,_),group in groupby(records,key):
        rows=list(group)
        if label=='unknown':
            continue
        start=rows[0]['t_s']
        presets=['hybrid','field']
        if any('bpf_present' in r for r in rows):presets.append('bpf')
        usable=[r for r in rows if r['t_s']>=start+2 and r.get('state')=='OK'
                and all(type(r.get(k+'_present')) is bool for k in presets)]
        result=dict(label=label,metres=metres,start_s=start,end_s=rows[-1]['t_s'],total=len(rows),paired=len(usable))
        result['bpf_unavailable']=sum(r.get('bpf_present') is None for r in rows) if 'bpf' in presets else None
        for preset in presets:
            hits=[r for r in usable if r[preset+'_present']]
            result[preset]=dict(active=len(hits),first_active_s=hits[0]['t_s'] if hits else None)
        yield result

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('log',type=Path)
    args=cli.parse_args()
    with args.log.open(encoding='utf-8') as f:
        results=list(intervals(json.loads(line) for line in f if line.strip()))
    print(json.dumps(results,indent=2))
    if not any(i['paired'] for i in results):
        raise SystemExit('No labeled intervals with paired decisions after warmup.')
