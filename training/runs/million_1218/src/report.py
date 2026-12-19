from pathlib import Path
import json
from collections import Counter
D=Path('runs/million_1218')
def read(p):return json.loads((D/p).read_text())
dataset=read('dataset.json')
h=read('heldout.json')
e=read('development.json')
times=read('timing.json')
out=[]
def line(s=''):out.append(s)
def table(header,rows):
    for row in (header,['---']*len(header),*rows):line('| '+' | '.join(map(str,row))+' |')
    line()
names=dict(reference='Reference',joint='Traffic + weather filter',plain='MLP without ordering loss',mlp='Physics MLP',transformer='Physics transformer',pair='MLP + transformer')
line('# Binary acoustic presence experiment | 18 December 2026')
line()
line('This experiment tests whether more varied training data and attention over acoustic features help detect drones. It has no identity or count output. All fits and reported timings are from deeptech. The live laptop default is unchanged.')
line()
line('**Recommendation.** Keep the current live detector unchanged. The small transformer plus MLP is worth a supervised comparison on new recordings. The pair had 110 additional distant detections in 1,000 new simulated groups, compared with 38 from the previous traffic and weather heads. It detected only 10 of 289 simulated 500 m examples and missed one of the four December 7 flight recordings. Standalone operation was fast, but the pair spent 54 of 128 generator-only updates in alarm. With the reference score as a ceiling the generator alerts cleared, while the filter stayed active on 11 of 13 site-background updates. Neither variant is ready to claim reliable absence.')
line()
line('The standalone transformer and MLP used nearly the same full processing time. The transformer advantage over the physics MLP on distant pairs had a 95% interval spanning zero. The physics ranking loss improved near detections for the MLP from 415 to 479 without improving distant detections. Only one initialization was tested for each architecture. This experiment cannot isolate the effect of increasing dataset size from the other changes.')
line()
line('## Dataset checks')
line()
table(['Source','Training windows','Validation windows','New test windows'],[[k]+[3*v['totals'].get(z,0) for z in ('train','val','test')] for k,v in dataset['families'].items()]+[['Total',*[dataset[z] for z in ('train','val','test')]]])
tot=Counter()
for f in dataset['families'].values():tot.update(f['counts'])
line(f"Each group has the same two-second background alone, with a distant drone mix, and with the same mix closer. Group seeds and full feature triplet hashes are distinct across partitions. The variants within a group share a single background and source mix. We also used {dataset['real']:,} real array feature windows. Of the 336,000 training groups, {tot['weather']:,} vary temperature and humidity, {tot['multiple']:,} contain multiple airborne sources, {tot['500m']:,} include 500 m simulations and {tot['wind']:,} include added wind. Existing data retains its original acoustic conditions.")
line()
line('## New synthetic comparison')
line()
line('The 1,000 unseen groups use new random seeds, different vehicle configurations, modified simulated machinery, held-out ESC-50 fold 5 sounds where present and December 7 backgrounds or the last eight seconds of the December 18 background. Prior recordings and the simulator recur across tests. No absolute field accuracy can be inferred. Each head uses its own 98th percentile control threshold from the new 1,000 validation groups. A detection counts only when its matched background had no alert. Each two-second clip is scored independently for this table.')
line()
names2={k:names[k] for k in ('plain','mlp','transformer','pair')}
names2['existing_joint_heads']='Earlier traffic and weather heads'
def hit(k,tag):
    v=h[k][tag]
    return f"{v['added']}/{v['n']}"
table(['Model','Control alerts /1,000','Near added /1,000','Distant added','Weak distant (−20 to −8 dB)','500 m simulated','Multiple sources'],[[v,h[k]['all']['control'],h[k]['all']['near']]+[hit(k,t) for t in ('all','weak','at500','multiple')] for k,v in names2.items()])
line('For the following comparisons, a gain is a correct additional distant detection from the first model where the second did not have one. The 95% intervals are based on 5,000 paired resamples of whole groups. They reflect sampling variation for these generated conditions, excluding uncertainty from retraining or changing the real recording site.')
line()
table(['Comparison','Gains','Losses','Difference in percentage points','95% interval'],[[k,v['gained'],v['lost'],round(v['difference_pp'],1),' to '.join(map(str,v['interval_pp']))] for k,v in read('paired.json').items()])
line('## Stream replays')
line()
line('The following development tests use the same temporal voting and machinery penalty. These tests have informed earlier choices. Each model has its own control calibration. Rates are clip counts. Raw alerts on mixed audio can include the underlying background. Read positive and negative counts together. Each filter uses the reference as an upper bound. Standalone heads score audio without the CNN and forests.')
line()
rows=[]
for k in list(names)+[m+'_filter' for m in ('plain','mlp','transformer','pair')]:
    q=e[k]
    name=names[k] if k in names else names[k[:-7]]+' filter'
    rows.append([name,q['-10'],q['0'],q['10'],q['esc50'],q['dec7_flights'],q['dec7_background'],q['generator'],q['site_tail']])
table(['Profile','−10 dB /24','0 dB /24','+10 dB /24','Environment /400','Flight /4','Background /4','Generator active /128','Site background active /13'],rows)
line('For road and construction cases each cell gives control alerts followed by additional drone detections. Tests use a drone mixed at 0 dB for vehicles, or a +20 dB reference at 10 m propagated to 100 m for equipment. The 144 machinery pairs repeat the same 24 sources in six weather conditions.')
line()
def paired(k,g):
    v=e[g][k]
    return str(v['controls'])+' / '+str(v['added'][1])
table(['Profile','Site vehicles, 24 pairs','Other vehicles, 24 pairs','Synthetic machinery, 144 pairs','Recorded tools, 24 pairs'],[[r[0]]+[paired(k,g) for g in ['road_site','road_other','machinery','recorded_tools']] for r,k in zip(rows,list(names)+[m+'_filter' for m in ('plain','mlp','transformer','pair')])])
line('## Compute and method')
line()
line('CPU inference on deeptech with two PyTorch threads. Full update time includes feature extraction on three arrays and voting, measured on 30 consecutive windows after warmup. Network capture and UI latency are excluded. Head timing measures a forward pass on three feature vectors. This is a server benchmark only.')
line()
table(['Model','Learned head parameters','Head median ms','Full median ms','Full p95 ms'],[[names[k],v.get('parameters','—'),v.get('head',{}).get('median_ms','—'),v['full']['median_ms'],v['full']['p95_ms']] for k,v in times.items() if 'full' in v])
line('The transformer has one two-head encoder with three tokens representing spatial coherence, microphone spectra and array-average spectra. It does not attend across time or across paired examples. Both physics models add a soft ordering penalty using distance-based spreading and the measured SNR change after propagation. All three fits weight inaudible examples less. The plain MLP shares initialization, optimizer schedule, examples and order with the physics MLP. The paired model averages calibrated scores. Temperature, humidity, SNR, source count and range are never model inputs.')
line()
line('The next reliable check is a separate session with synchronized flight and no-flight times, including vehicles and construction equipment. Compare false alarms per hour, event recall and onset delay. No 500 m capability is established.')
Path('reports/MILLION_1218.md').write_text('\n'.join(out)+'\n')
