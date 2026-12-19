"""Matched binary comparisons. Keep positive and negative versions of a scene together."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from skyear.any_drone import fuse
from skyear.clean_presence import updates
from skyear.hybrid import combine,smooth
from skyear.portable import BinaryForest
from skyear.presence import array_scores
from train_any import SPLIT,OUT,load_session

CLEAN = Path('runs/clean_presence')
BASE = json.loads((CLEAN/'config.json').read_text())
FOREST = BinaryForest(BASE['forest'])


def original(sid):
    if sid.startswith('R'):
        with np.load(CLEAN/'cache'/(sid+'.npz')) as f:
            return f['raw']
    with np.load('runs/supervisor/c2p_v3.npz') as cnn, np.load('runs/supervisor/features/'+sid+'.npz') as f:
        return combine(cnn[sid],array_scores(FOREST,f['feat'],f['valid']),f['valid'])


def decision(raw,v,cfg):
    r = list(updates(raw,v['valid'],v['gaps'],v['penalty'],cfg))
    starts = [row['t_s'] for row in r if row['alarm_onset']]
    return dict(starts=len(starts),first_s=starts[0] if starts else None,
                active=sum(row['alarm'] for row in r),alert=bool(starts))


def compare(old,extra,v,cfg):
    return dict(clean=decision(old,v,BASE),combined=decision(fuse(old,extra,v['penalty']),v,cfg),
                windows=len(old),blind=int((~v['valid'].any(1)).sum()))


def field():
    aux=json.loads((OUT/'model.json').read_text())
    cfg=dict(BASE,auxiliary=aux['forest'],auxiliary_sha256=aux['forest_sha256'])
    report={}
    with np.load(OUT/'field_logits.npz') as raw:
        cal=[]
        for sid in SPLIT['calibration']:
            v=load_session(sid)
            cal.append(smooth(fuse(original(sid),raw[sid],v['penalty'])))
        cfg['calibration_check_q995']=float(np.nanquantile(np.concatenate(cal),.995))
        (OUT/'config.json').write_text(json.dumps(cfg,indent=2))
        for sid in SPLIT['test']+[f'R{i:03d}' for i in range(1,13)]:
            v=load_session(sid)
            row=compare(original(sid),raw[sid],v,cfg)
            report[sid]=row
            print(sid[:33],row['windows'],[(row[k]['active'],row[k]['starts'],row[k]['first_s']) for k in ('clean','combined')])
    print('threshold',cfg['threshold'])
    return report,cfg


def stress(cfg):
    matched=json.loads((CLEAN/'clean_stress.json').read_text())['rows']
    ref=json.loads(Path('reports/hybrid_stress.json').read_text())['rows']
    rows=[]
    with np.load(OUT/'stress_scores.npz') as f:
        for i,meta in enumerate(json.loads(str(f['meta']))):
            r = ref[i]
            assert all(r[k]==meta[k] for k in meta)
            # Restore raw logits from the archived causal EMA for the exact same mixtures.
            s=np.array([q if q is not None else np.nan for q in r['scores']])
            prev=np.r_[np.nan,s[:-1]]
            old=np.where(np.isfinite(prev),(s-(1-BASE['alpha'])*prev)/BASE['alpha'],s)
            v={k:f[k][i] for k in ('valid','gaps','penalty')}
            a=compare(old,f['raw'][i],v,cfg)
            assert a['clean']['alert']==matched[i]['alarm'],i
            rows.append(dict(meta,**a))
    for k in (10,0,-10,'esc50'):
        group=[r for r in rows if ('esc50' if r['id']>=1000 else r['db'])==k]
        print(k,len(group),[sum(x[m]['alert'] for x in group) for m in ('clean','combined')])
    return rows


def ranges(cfg):
    rows=[]
    with np.load(OUT/'range_scores.npz') as f:
        data=dict(f)
    docs=json.loads(str(data['meta']))
    for i in range(24):
        with np.load(OUT/'baseline'/'scenes'/f'range_{i:02d}.npz') as old:
            assert json.loads(str(old['meta']))==docs[50*i:50*i+50]
            for j,original_raw in enumerate(old['raw']):
                idx=50*i+j
                v={k:data[k][idx] for k in ('valid','gaps','penalty')}
                assert np.array_equal(old['valid'][j],v['valid'])
                rows.append(dict(docs[idx],**compare(original_raw,data['raw'][idx],v,cfg)))
    controls={(r['event'],r['noise']):r for r in rows if r['count']==0}
    grouped=defaultdict(list)
    for r in rows:
        key=(r['noise'] is not None,r.get('meters',0),r['count'],r.get('reference_db',0))
        grouped[key].append(r)
    summary=[]
    for key,group in sorted(grouped.items()):
        noisy,meters,count,ref=key
        line=dict(noisy=noisy,meters=meters,count=count,reference_db=ref,total=len(group))
        for m in ('clean','combined'):
            line[m]=sum(r[m]['alert'] for r in group)
            line[m+'_new']=sum(r[m]['alert'] and not controls[r['event'],r['noise']][m]['alert'] for r in group)
        summary.append(line)
        if meters in (0,500):
            print(line)
    return dict(summary=summary,rows=rows)


if __name__=='__main__':
    import sys
    recordings,cfg=field()
    results=dict(field=recordings,stress=stress(cfg))
    if '--skip-range' not in sys.argv:
        results['range']=ranges(cfg)
    (OUT/('metrics.json' if 'range' in results else 'preliminary.json')).write_text(json.dumps(results,indent=1,allow_nan=False))
