from fit import *
from balanced import Detector,mix_scores,read
from stream import REF,History
from skyear.clean_presence import updates
def test(det,split):
    meta,v=synthetic(split)
    h,r=det.encoder.encode(v)
    event={}
    for c in read(D/'sweep.json'):
        if c['weight'] not in (0.,det.config['weight']):continue
        mode=c['mode']
        key='balanced' if c['weight'] else 'pair'
        y=mix_scores(h,det.model,v['valid'],c['weight'])
        peak=maxima(y,r,v,mode)
        event[key+'_'+mode]=peak>c['threshold']
        if key=='balanced':event['sensitive_'+mode]=peak>c['synthetic_cut']
    event['conservative']=maxima(logits(h,det.model,'spatial'),r,v,'kalman')>read(D/'config.json')['threshold']
    # Use only frames from that scene in each time series. All test boards are healthy.
    hist=History()
    assert v['valid'].all()
    x=v['x'].reshape(-1,7,3,126)
    m=v['valid'].reshape(-1,7,3)
    import torch
    with torch.inference_mode():
        t=torch.as_tensor(x.transpose(0,2,1,3).copy().reshape(-1,7,126))
        raw=torch.cat([hist.net(b) for b in t.split(192)]).numpy()
        temporal=(raw.reshape(-1,3,7).mean(1)-hist.cfg['traffic_floor'])/max(.6,hist.cfg['traffic_high']-hist.cfg['traffic_floor'])
        np.testing.assert_allclose(temporal[1],hist.evidence(x[1],m[1]),atol=.0001)
    for name,z in [('pair',h[:,0].reshape(-1,7)),('temporal',temporal)]:
        event[name]=np.array([any(q['alarm'] for q in updates(REF['threshold']+1.4*s,mask,g,p,REF)) for s,mask,g,p in zip(z,m,v['gaps'].reshape(-1,7,3),v['penalty'].reshape(-1,7))]).reshape(-1,4)
    kinds=np.array([a['kind'] for a in meta])
    out={}
    for k,z in event.items():
        out[k]={'all':counts(z),**{str(kind):counts(z[kinds==kind]) for kind in np.unique(kinds)}}
        for count in (1,2):
            selected=np.array([row['count']==count for row in meta])
            if selected.any():out[k][str(count)+'source']=counts(z[selected])
        print(k,out[k])
    (D/(split+'_results.json')).write_text(json.dumps(out,indent=2))
    (D/(split+'_events.json')).write_text(json.dumps(dict(metadata=meta,alerts={k:v.tolist() for k,v in event.items()})))
def recordings(det,name='balanced'):
    out={}
    for sid in SPLIT['test']+['R001','R004','R008','R009','R010','R012','check_2']+['R001b']+[p.stem for p in sorted((D/'cache').glob('field_*.npz'))]:
        if sid.startswith('field_'):
            with np.load(D/'cache'/(sid+'.npz')) as f:v=dict(f)
            if not len(v['valid']):
                out[sid]=dict(windows=0,reason='No complete session')
                continue
        elif sid=='R001b':v=real('R001',slice(66,None))
        else:v=real(sid,slice(44,None) if sid=='check_2' else slice(None))
        y,r,m,g,p=det.predict(v)
        rows=list(series(y,r,m,g,p,det.config['threshold']))
        z=dict(windows=len(y),blind=sum(q['state']=='BLIND' for q in rows),degraded=sum(q['state']=='DEGRADED' for q in rows),
        active=sum(q['alarm'] for q in rows),onsets=[q['t_s'] for q in rows if q['alarm_onset']],max_vote=max((q['vote'] for q in rows if q['vote'] is not None),default=None))
        print(sid,z)
        out[sid]=z
    (D/(name+'_recordings.json')).write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    det=Detector()
    recordings(det)
    recordings(Detector(True),'sensitive')
    test(det,'test')
    test(det,'challenge')
