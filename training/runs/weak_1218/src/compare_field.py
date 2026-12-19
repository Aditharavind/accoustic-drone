from experiment import *
import csv
seg={s['key']:s['start'] for s in read(D/'segments.json')}
eng=Engines()
cfg=read(D/'config.json')['selected']
out={}
prior=read(K/'sensitive_recordings.json')
with (D/'field_comparison.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['session','relative_s','state','previous_alarm','selected_alarm','selected_onset','arrays_available'])
    for p in sorted((D/'cache').glob('field_*.npz')):
        v=eng.predict(unpack(p))
        old=old_rows(v,cfg)
        new=replay_scores(v,cfg)
        row=dict(n=len(new),blind=sum(q['state']=='BLIND' for q in new),old=sum(int(q['alarm']) for q in old),selected=sum(int(q['alarm']) for q in new),
            old_only=sum(int(a['alarm'] and not b['alarm']) for a,b in zip(old,new)),
            new_only=sum(int(b['alarm'] and not a['alarm']) for a,b in zip(old,new)))
        assert row['old']==prior[p.stem]['active']
        print(p.stem,row)
        out[p.stem]=row
        for a,b in zip(old,new,strict=True):
            assert a['state']==b['state']
            valid=a['state']!='BLIND'
            w.writerow([p.stem[6:],round(b['t_s']+seg.get(p.stem,0.),3),a['state'],int(a['alarm']) if valid else '',int(b['alarm']) if valid else '',int(b['alarm_onset']),b['arrays_used']])
summary={k:sum(v[k] for v in out.values()) for k in row}
assert summary['n']==2060
print(summary)
(D/'field_results.json').write_text(json.dumps(dict(summary=summary,sessions=out),indent=1))
