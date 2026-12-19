from pathlib import Path
import json
D=Path('runs/temporal_1218')
def read(k):return json.loads((D/(k+'.json')).read_text())
meta=read('dataset')
cfg=read('config')
s=read('sequences')
e=read('development')
live=read('live')
labels={'temporal':'Time transformer','trained_no_context':'Trained without history','no_history':'History removed at inference','previous_pair':'Earlier MLP + transformer','pair':'Earlier MLP + transformer','reference':'Reference ensemble','joint':'Traffic + weather filter','temporal_filter':'Time transformer filter','pair_filter':'Earlier pair filter','filtered':'Time transformer filter'}
lines=[]
def line(t=''):lines.append(t)
def table(cols,rows):
    for r in (cols,['---']*len(cols),*rows):line('| '+' | '.join(map(str,r))+' |')
    line()
line('# Five-second temporal transformer | 18 December 2026')
line()
line('The model returns one binary acoustic alert for any number of drones. Input loss yields an unknown state. All computation and tests ran on deeptech. The live laptop model remains unchanged.')
line()
line('**Recommendation.** Keep the current live configuration. The five-second transformer detected 90 distant cases versus 81 from the earlier pair, while background alerts rose from 8 to 18. The two models detected the same 10 of 175 faint examples. The additional distant detections are uncertain, and the transformer performed worse on the recorded generator and the simulated machinery replays. It is suitable for offline comparisons only.')
line()
line('## New sequence test')
line()
line('Each row uses 500 new five-second groups. A group includes the same noise alone and with the same source mix at two distances. A positive requires three above-threshold windows with source overlap and a quiet matched background. Each model uses its own threshold chosen for 4% control alerts on the separate 500-group validation split. This comparison isolates the acoustic model from the live voting and machinery guard.')
line()
def frac(v,k):return f"{v[k]['far']}/{v[k]['n']}"
keys=['previous_pair','trained_no_context','no_history','temporal']
table(['Model','Control alerts /500','Near added /500','Far added','Weak far (−20 to −8 dB)','500 m simulation','Multiple drones','Start or stop within clip'],[[labels[k],s[k]['all']['controls'],s[k]['all']['near']]+[frac(s[k],tag) for tag in ['all','weak','at500','multiple','onoff']] for k in keys])
line('A gain is a distant detection by the time transformer where its comparator failed. The 95% intervals resample whole groups 5,000 times. They capture variation within the generated scenes. Repeated use of background recordings and common simulation code limits generalization to other locations.')
line()
table(['Time transformer compared with','Gains','Losses','Difference in percentage points','95% interval'],[[labels[k],v['gains'],v['losses'],round(v['difference_pp'],1),' to '.join(map(str,v['ci']))] for k,v in s['deltas'].items()])
line('## Sensitivity to the threshold')
line()
line('Each column gives a target control alert percentage on the validation split. Each cell shows actual test control alerts followed by additional distant detections, each out of 500. The relative ranking changes with the threshold. These diagnostic settings have not been applied to live use.')
line()
sweep=read('sweep')
table(['Profile','1%','2%','4%','8%'],[[labels[k]]+[str(i['alerts'])+' / '+str(i['far']) for i in sweep[k]] for k in keys])
line('## Recorded and simulated development replays')
line()
line('These tests apply full rolling decisions to the same clips used for earlier comparisons. Alert counts on positive clips can include background triggers. The filtered version caps the reference score with the new model. It cannot recover a flight that the reference missed.')
line()
profiles=['reference','joint','pair','temporal','pair_filter','temporal_filter']
table(['Model','−10 dB /24','0 dB /24','+10 dB /24','Environmental alerts /400','Flight sessions /4','Background sessions /4','Generator active /128','Site background active /13'],[[labels[k]]+[e[k][col] for col in ['-10','0','10','esc50','dec7_flights','dec7_background','generator','site_tail']] for k in profiles])
line('Each cell below gives control alerts followed by additional drone detections. The vehicle mix uses a 0 dB signal-to-noise ratio. The equipment tests simulate a 100 m source at a +20 dB reference level at 10 m. The 144 machinery pairs reuse 24 sources across six weather conditions.')
line()
def paired(k,tag):
    v=e[tag][k]
    return f"{v['controls']} / {v['added'][1]}"
table(['Model','Site vehicles /24','Other vehicles /24','Synthetic machinery /144','Recorded tools /24'],[[labels[k]]+[paired(k,t) for t in ['road_site','road_other','machinery','recorded_tools']] for k in profiles])
line('## Streaming test')
line()
line('The 24-second demonstration has a continuous jackhammer and a drone from 6 to 16 seconds. The CPU timings use two threads on deeptech and exclude network and UI overhead. Replay and streaming scores were checked on all 45 windows, with additional tests for loss of one or all boards and a clock gap.')
line()
def switches(v):
    return ', '.join(('on' if on else 'off')+f' at {t:g} s' for t,on in v['changes'][1:]) or 'No alert'
table(['Profile','Demo transitions','Median ms','95th percentile ms'],[[labels[k],switches(v),round(v['median_ms'],2),round(v['p95_ms'],2)] for k,v in live.items()])
line('## Training')
line()
v=meta['train']
line(f"The selected time model is from epoch {cfg['validation']['epoch']} of {cfg['epochs']}. It has {cfg['weights']:,} parameters including the frozen feature transformer. A trainable MLP and a frozen spectral transformer were initialized from the previous run. A four-head causal encoder reads seven overlapping two-second windows, advancing every half second. It can produce a score at two seconds and builds its full context by five seconds. The detector uses votes before turning a score into an alert.")
line()
line(f"An auxiliary loss reused all {meta['previous_windows']:,} previous synthetic training windows once across the run. The new {v['groups']:,} training groups provided 12,000 continuous five-second variants or 84,000 overlapping windows. There were {meta['real_sequences']:,} available rolling real array sequences sampled with session weights. Matching backgrounds and gains support a physics loss that favors stronger evidence at closer distances. Weak-signal weighting avoids treating severely masked sound as a certain detection. The model never receives distance, control labels or weather as inference inputs.")
line()
line(f"Of the 4,000 training groups, {v['multiple']:,} include multiple sources, {v['500m']:,} include 500 m, {v['wind']:,} have added wind, {v['machinery']:,} have construction noise and {v['vehicles']:,} have road traffic. Groups contain steady, changing or intermittent rotor acoustics. Temperature spans −10°C to 45°C and relative humidity 15% to 95%. Flight scenes use one to four sources. The simulated 500 m test does not verify a physical operating range.")
line()
line('No physical test was possible with the array disconnected. The next field comparison should measure missed flight events, time to first alert and false alarms per hour on a new site with independent flight times.')
Path('reports/TEMPORAL_1218.md').write_text('\n'.join(lines)+'\n')
