"""Compare detection and control errors at fixed thresholds on identical audio."""
from bench import *
import csv,sys,os
from collections import defaultdict
sets={'road':(CHANGE,288),'entry':(D,144),'unseen':(PREV,288),'finalroad':(PREV,288),'esc':(D,100),'far':(CHANGE,96),'fresh':(ROOT,288),'challenge':(D,144)}
names=['baseline','candidate','sensitive']
def flags(a,good,z,rules):
    return dict(baseline=a,**{k:apply(a,good,peak(z,rules[k]),rules[k]) for k in names[1:]})
def compare(out,meta):
    measured={k:metric(y,meta) for k,y in out.items()}
    def results(m):
        stats={}
        bc,bg,bh,_=measured['baseline']
        for k,(c,g,h,times) in measured.items():
            med=[float(np.nanmedian(v)) if np.isfinite(v).any() else None for v in times[m].T]
            stats[k]=dict(n=int(m.sum()),false=int(c[m].sum()),gross=g[m].sum(0).tolist(),credited=h[m].sum(0).tolist(),lost=(bh&~h)[m].sum(0).tolist(),gained=(h&~bh)[m].sum(0).tolist(),median_s=med,added_false=int((c&~bc)[m].sum()))
        return stats
    report={'all':results(np.ones(len(meta),bool))}
    for key in ('kind','count','plate'):
        for value in sorted({r.get(key) for r in meta}-{None},key=str):
            report[key+'_'+str(value)]=results(np.array([r.get(key)==value for r in meta]))
    if 'levels' in meta[0]:report['median_db']=np.median([m['levels'] for m in meta],0).round(2).tolist()
    if len(set(m.get('event') for m in meta))==24:
        ids=np.asarray([m['event'] for m in meta])
        samples=np.random.default_rng(812).integers(0,24,(5000,24))
        def packs(r):return np.column_stack([r[0],r[2]]).astype('f')
        intervals={}
        for k in names[1:]:
            diff=packs(measured[k])-packs(measured['baseline'])
            by=np.stack([diff[ids==i].mean(0) for i in range(24)])
            intervals[k]=np.quantile(by[samples].mean(1)*100,[.025,.975],axis=0).round(2).tolist()
        report['event_cluster_delta_pp']=intervals
    return report
def scenes(b,key,cfg):
    a,good,z,m=b.groups(key,*sets[key])
    if key=='entry':
        for q in m:q['start']=3.
    out=flags(a,good,z,cfg)
    if any('start' in q for q in m):
        t=2.+np.arange(a.shape[-1])*.5
        for y in out.values():
            start=np.array([q['start'] for q in m])[:,None,None]
            assert not ((y!=y[:,:1,:])&(t<=start)).any()
    result=compare(out,m)
    if key!='fresh':
        prior=read(PREV/(key+'_results.json'))['all']['balanced']
        ref=result['all']['baseline']
        assert prior['control'][0]==ref['false'] and prior['credited']==ref['credited'],(prior,ref)
    print(key,result['all'])
    save(key,result)
def measure_real(b,key,cfg):
    old=read(PREV/('recordings.json' if key=='real' else 'field_results.json'))
    rows=[];summary={}
    starts={m['key']:m['start'] for m in read(D/'segments.json')}
    for sid,record in old.items():
        name=sid if key=='field' else 'real_'+('R001' if sid=='R001b' else sid.split('@')[0])
        v=archive(D/'cache'/(name+'.npz'))
        use=slice(66,None) if sid=='R001b' else slice(44,None) if sid=='check_2@test' else slice(None)
        v={k:x[use] for k,x in v.items()}
        a,good,z=b.score(v);out=flags(a,good,z,cfg)
        assert int(a.sum())==record['balanced']
        valid=v['valid'].any(-1)
        group=('flight' if '__drone__' in sid or sid in ['R004','R008','R009','R010','R012'] else 'background') if key=='real' else 'unknown'
        result=dict(group=group,n=len(a),usable=int(valid.sum()),healthy=int(good.sum()))
        for k,y in out.items():
            times=np.flatnonzero(y&~np.r_[False,y[:-1]])*.5+2
            result[k]=dict(active=int(y.sum()),onsets=len(times),first=None if not len(times) else float(times[0]))
            assert not (y&~valid).any()
        for j in range(len(a)):
            rows.append([sid,round(starts.get(sid,0)+2+j*.5,3),int(v['valid'][j].sum()),*[int(out[k][j]) if valid[j] else '' for k in names]])
        summary[sid]=result
    with (ROOT/(key+'_replay.csv')).open('w') as f:
        w=csv.writer(f);w.writerow(['session','end_s','arrays',*names]);w.writerows(rows)
    for g in set(z['group'] for z in summary.values()):
        r=[z for z in summary.values() if z['group']==g]
        print(g,'sessions',len(r),'usable',sum(z['usable'] for z in r),{k:(sum(z[k]['active']>0 for z in r),sum(z[k]['active'] for z in r),sum(z[k]['onsets'] for z in r)) for k in names})
    save(key,summary)
if __name__=='__main__':
    cfg=read(ROOT/'settings.json')
    b=Trial()
    for key in sys.argv[1:]:
        if key in ('real','field'):measure_real(b,key,cfg)
        else:scenes(b,key,cfg)
