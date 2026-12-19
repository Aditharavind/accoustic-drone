"""Verify split hygiene, scoring parity and paired differences by source event."""
from experiment import *
import hashlib
def generators():
    parts={};seen=set()
    for split in ('train','tune','challenge','test','esc','range'):
        paths=sorted((D/'cache').glob(split+'_*.npz'))
        meta=[];digests=set()
        for p in paths:
            with np.load(p) as f:
                meta+=json.loads(str(f['meta']))
                if split=='train':
                    for row in f['fine']:
                        h=hashlib.sha256(row.tobytes()).hexdigest()
                        assert h not in digests
                        digests.add(h)
        ids=set(int(a['seed']) for a in meta)
        assert len(meta)==len(ids) and seen.isdisjoint(ids)
        seen.update(ids)
        parts[split]={'groups':len(ids),'seed':[min(ids),max(ids)]}
    print(parts)
    assert len(seen)==6000+384+288+144+400+192
    return parts
def paired():
    audit={}
    for split in ['challenge','test','esc','range']:
        a=read(D/(split+'_alerts.json'))
        with np.load(D/(split+'_pred.npz')) as f:meta=json.loads(str(f['meta']))
        who=np.array([m['event'] for m in meta])
        def events(k):
            rows=np.array(a[k])
            rows[:,1:] &= ~rows[:,:1]
            return rows.astype(int)
        diff=events('selected')-events('old')
        q=dict(gains=(diff>0).sum(0).tolist(),losses=(diff<0).sum(0).tolist())
        if split!='esc':
            assert len(np.unique(who))==24
            means=np.stack([diff[who==i].mean(0) for i in range(24)])
            groups=np.random.default_rng(7011).integers(0,24,(10000,24))
            q['interval_pct']=np.quantile(means[groups].mean(1)*100,[.025,.975],axis=0).round(3).tolist()
        if split=='range':
            level=np.array([m['snr'] for m in meta])
            q['received_db_median']=np.median(level,axis=0).round(2).tolist()
        audit[split]=q
    print(audit)
    return audit
def validate():
    profiles=read(D/'config.json')
    for split in ['tune','challenge','range','test','esc']:
        with np.load(D/(split+'_pred.npz')) as f:v={k:f[k] for k in f if k!='meta'}
        for name in ['selected','short','persistent','old']:
            c=profiles[name]
            flags=alerts(v,c)
            for i in range(0,len(v['pred']),7):
                for j in range(v['pred'].shape[1]):
                    q=subset(v,i,j)
                    rows=old_rows(q,c) if name=='old' else replay_scores(q,c)
                    assert bool(flags[i,j])==any(x['alarm'] for x in rows)
    print('Decisions match')
if __name__=='__main__':
    validate()
    (D/'audit.json').write_text(json.dumps(dict(groups=generators(),paired=paired()),indent=2))
