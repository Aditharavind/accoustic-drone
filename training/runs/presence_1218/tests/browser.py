"""Check actual Firefox rendering, stale alarms, keyboard-free operation and API health."""
from monitor import Monitor,serve,stamp
from pathlib import Path
import subprocess,socket,requests,time,json,base64,signal,os
req=requests.Session()
req.trust_env=False
dir=Path('runs/presence_1218')
m=Monitor('baseline')
http=serve(m,0)
url='http://127.0.0.1:'+str(http.server_port)
with socket.socket() as s:
    s.bind(('127.0.0.1',0))
    port=str(s.getsockname()[1])
base='http://127.0.0.1:'+port
proc=subprocess.Popen(['geckodriver','--port',port,'--host','127.0.0.1'],start_new_session=True)
session=''
def post(path,data):
    res=req.post(base+session+path,json=data,timeout=23)
    assert res.status_code==200,(res.status_code,res.text[:220])
    return res.json()['value']
def js(code):
    return post('/execute/sync',dict(script=code,args=[]))
def get(endpoint,code):
    r=req.get(url+'/'+endpoint,timeout=2)
    assert r.status_code==code,(endpoint,r.status_code,r.text[:160])
    return r.json()
try:
    for i in range(40):
        try:
            if req.get(base+'/status',timeout=.3).ok: break
        except requests.ConnectionError: time.sleep(.15)
    session='/session/'+post('/session',{'capabilities':{'alwaysMatch':{'browserName':'firefox','moz:firefoxOptions':{'args':['-headless']}}}})['sessionId']
    post('/window/rect',dict(width=1210,height=900))
    post('/url',{'url':url})
    rows=json.loads((dir/'R008_loopback.json').read_text())
    for i,expected in [(0,'Signal unavailable'),(6,'No drone detected'),(11,'Drone detected')]:
        r=rows[i].copy()
        r['utc']=stamp()
        m.publish(r)
        time.sleep(.67)
        print('browser',js('return [document.getElementById("title").textContent,document.getElementById("health").textContent,innerWidth,document.documentElement.scrollWidth]'))
        assert js('return document.getElementById("title").textContent')==expected
        assert get('livez',200)['alive']
        get('healthz',503 if not i else 200)
        if not i:
            img=req.get(base+session+'/screenshot').json()['value']
            (dir/'dashboard_test.png').write_bytes(base64.b64decode(img))
    time.sleep(2)
    assert not get('livez',503)['alive'] and get('healthz',503)['drone_present'] is None
    assert js('return document.getElementById("title").textContent')=='Signal unavailable'
    post('/window/rect',dict(width=390,height=844))
    m.publish(rows[0])
    time.sleep(.64)
    print('Mobile',js('return [innerWidth,document.documentElement.scrollWidth]'))
    assert js('return innerWidth>=document.documentElement.scrollWidth')
    print('Dashboard and health checks passed')
finally:
    if session:req.delete(base+session,timeout=5)
    http.shutdown()
    http.server_close()
    if proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
