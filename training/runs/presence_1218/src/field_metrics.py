"""Generate a session report using only confirmed time spans. No training or threshold selection."""
import datetime, json, sys
from pathlib import Path

def summarize(labels, logs):
    marks=[json.loads(line) for line in labels.read_text().splitlines()]
    if len(marks)<2:return []
    samples={}
    for name in sorted(logs.glob('presence.jsonl*'),reverse=True):
        with name.open() as f:
            for line in f:
                try:r=json.loads(line)
                except json.JSONDecodeError:continue
                t=datetime.datetime.fromisoformat(r['utc']).timestamp()-r['proc_ms']/1000
                if marks[0]['t']<=t<=marks[-1]['t']:
                    samples[t]=r
    output=[]
    for left,right in zip(marks,marks[1:]):
        label=left['label']
        if label=='unknown':continue
        # Wait for a full two-second audio window to have arrived within the marked interval.
        rows=[(t,r) for t,r in sorted(samples.items()) if left['t']+2<=t<right['t']]
        use=[(t,r) for t,r in rows if r['drone_present'] is not None]
        alarms=[t for t,r in use if r['drone_present']]
        onsets=[t for t,r in use if r['alarm_onset']]
        output.append(dict(label=label,distance_m=left.get('distance_m'),duration_s=round(right['t']-left['t'],2),
            usable=len(use),blind=len(rows)-len(use),healthy=sum(r['state']=='OK' for t,r in use),
            active=len(alarms),starts=len(onsets),first_active_s=round(alarms[0]-left['t'],2) if alarms else None,
            any_alert=bool(alarms) if use else None,profiles=sorted({r['profile'] for _,r in rows})))
    return output

def save(path,logs):
    report=summarize(path,logs)
    path.with_suffix('.summary.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    file=Path(sys.argv[1])
    print(json.dumps(save(file,file.parent.parent),indent=2))
