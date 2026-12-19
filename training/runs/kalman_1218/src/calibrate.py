from fit import *
from balanced import Conservative,mix_scores
def run():
    det=Conservative()
    # R001 first ~30 s for calibration, hold back the second half.
    backgrounds=[real(s) for s in SPLIT['calibration']]+[real('R001',slice(60)),real('check_2',slice(32,39))]
    _,v=synthetic('tune')
    scenes=[(w,*det.encoder.encode(w)) for w in [v]+backgrounds]
    results=[]
    for weight in [0.,.25,.5,.75,1.,1.5]:
        for mode in ['fixed','kalman']:
            scores=[]
            for scene,h,r in scenes:
                raw=mix_scores(h,det.model,scene['valid'],weight)
                scores.append(maxima(raw,r,scene,mode))
            # 16 / 384 false alarm budget. Do not alert on calibration-only real backgrounds.
            sort=np.sort(scores[0][:,0])
            cut=max(float(sort[-17:-15].mean()),float(max(scores[1:]))+.01)
            ctrl,added=counts(scores[0]>cut)
            info=dict(weight=weight,mode=mode,threshold=cut,control=ctrl,added=added,
                      real_max=[float(x) for x in scores[1:]],synthetic_cut=float(sort[-17:-15].mean()))
            print(info)
            results.append(info)
    # Choose without opening challenge results. Prefer lower nuisance at similar recall.
    selected=max([a for a in results if a['mode']=='kalman' and a['weight']>0],key=lambda a:a['added']-a['control'])
    config=dict(**selected,alpha=1.,offset=selected['threshold']-results[1]['threshold'],sha256=det.config['sha256'])
    (D/'balanced.json').write_text(json.dumps(config,indent=2))
    (D/'sweep.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
