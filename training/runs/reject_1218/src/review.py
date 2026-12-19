"""Private, offline previews to help verify disputed field intervals. Never used for training."""
from pathlib import Path
from skyear.pkt import REC
import numpy as np
import csv,json,io,base64,os,html,wave
from scipy.io.wavfile import write
D=Path('runs/reject_1218')
segments={q['key'][6:]:q['start'] for q in json.loads(Path('runs/weak_1218/segments.json').read_text())}
def preview(session,lo,hi):
    root=Path('field_recordings_20261218')/session.split('_segment')[0]
    p=root/'B2.pkt'
    rec=np.memmap(p,dtype=REC,mode='r',shape=p.stat().st_size//REC.itemsize)
    seq=rec['p'][:,4:8].copy().view('<u4').ravel().astype('i8')
    if session in segments:
        cuts=np.flatnonzero(np.diff(seq)>20000)+1
        assert len(cuts)==1
        cut=int(cuts[0])
        part=slice(None,cut) if session.endswith('segment1') else slice(cut,None)
        rec=rec[part];seq=seq[part]
    assert np.all(np.diff(seq)>0)
    seq-=seq[0]
    first=max(0,round((lo-segments.get(session,0)-3)*4000))
    last=min(seq[-1]+1,round((hi-segments.get(session,0)+1)*4000))
    valid=(seq>=first)&(seq<last)
    packet=rec['p'][valid]
    assert len(packet)>1000 and np.all(packet[:,:4]==[235,144,85,204])
    samples=packet[:,16:].copy().view('<i2').reshape(-1,4,128).mean(-1)
    audio=np.zeros((last-first,4),'f');audio[seq[valid]-first]=samples
    audio=audio.ravel();audio-=audio.mean()
    dest=io.BytesIO()
    write(dest,16000,(audio*(22600/max(1,abs(audio).max()))).astype('<i2'))
    with wave.open(io.BytesIO(dest.getvalue()),'rb') as wav:
        assert wav.getframerate()==16000 and wav.getnframes()==len(audio)
    return base64.b64encode(dest.getvalue()).decode()
def page():
    groups=[]
    with open(D/'review_template.csv') as f:
        for r in csv.DictReader(f):
            if not groups or r['session']!=groups[-1][-1]['session'] or float(r['relative_s'])-float(groups[-1][-1]['relative_s'])>.65:groups.append([])
            groups[-1].append(r)
    out=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SkyEar | Field audio review</title>
<style>body{font:17px/1.5 system-ui;color:#173346;background:#f4f7f8;max-width:740px;padding:22px;margin:auto}article{background:white;border:1px solid #cfdee3;border-radius:12px;padding:18px;margin:14px 0}h1{line-height:1.2}h2{font-size:18px;margin:0 0 8px}audio{width:100%}select,button{font:inherit;color:inherit;padding:7px;border:1px solid #aec1c7;background:white;border-radius:7px}button{cursor:pointer;color:white;background:#006b60;padding:11px 22px}label{margin:8px 12px 0 0;display:inline-block}small{color:#456374}</style>
<main><small>SKYEAR &nbsp; / &nbsp; 18 DEC 2026 &nbsp; / &nbsp; IST</small><h1>Field audio review</h1>
<p>These clips cover moments when detector versions disagreed. Times mark the ends of the disputed two-second windows. Each preview includes nearby audio and uses a level-adjusted average from array B2. Start at low volume.</p>
<p>Use flight notes or direct observation to label each interval. Leave uncertain sounds marked unknown. Labels stay in this tab until you export them.</p>''']
    for g in groups:
        a,b=g[0],g[-1]
        t=a['end_IST']+(' – '+b['end_IST'] if len(g)>1 else '')
        wav=preview(a['session'],float(a['relative_s']),float(b['relative_s']))
        out.append(f'<article data-session="{html.escape(a["session"])}" data-first="{a["relative_s"]}" data-last="{b["relative_s"]}"><h2>{t} IST</h2><audio controls preload="none" src="data:audio/wav;base64,{wav}"></audio>')
        for k in ['Drone','Vehicle','Machinery']:
            out.append(f'<label>{k} <select><option>Unknown</option><option>Yes</option><option>No</option></select></label>')
        out.append('</article>')
    out.append('''<button id="save">Export labels as CSV</button></main><script>
document.getElementById('save').onclick=()=>{
const rows=['session,first_window_end_s,last_window_end_s,drone,vehicle,machinery'];
for(const el of document.querySelectorAll('article')){
const v=el.dataset;
rows.push([v.session,v.first,v.last,...Array.from(el.querySelectorAll('select'),s=>s.value)].join(','));
}
const link=document.createElement('a');
link.href=URL.createObjectURL(new Blob([rows.join('\\n')+'\\n'],{type:'text/csv'}));
link.download='skyear_field_labels.csv';
link.click();
setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
</script></html>''')
    os.umask(0o077)
    (D/'field_review.html').write_text(''.join(out))
    print('Clips',len(groups),'updates',sum(map(len,groups)))
if __name__=='__main__':page()
