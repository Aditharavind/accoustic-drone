import os,zipfile,subprocess,sys,hashlib,tempfile,shutil
from pathlib import Path
z=Path.home()/'Desktop/SkyEar8_Hybrid_Windows_x64.zip'
with tempfile.TemporaryDirectory(prefix='SkyEar portable test ') as t,zipfile.ZipFile(z) as package:
    package.extractall(t)
    app=Path(t)/'SkyEar360'
    for f in ['runtime/python.exe','runtime/python312.dll','runtime/msvcp140.dll','runtime/msvcp140_atomic_wait.dll','runtime/vcruntime140_1.dll','runtime/vcruntime140.dll']:
        with (app/f).open('rb') as r:
            assert r.read(2)==b'MZ'
            r.seek(60)
            ptr=int.from_bytes(r.read(4),'little')
            r.seek(ptr)
            assert r.read(6)==b'PE\0\0d\x86'
    for p in ('SkyEar360.bat','Check_model.bat','app.py','presence_client.py','presence_panel.py','presence_worker.py','start.py','demo.npz'):
        assert (app/p).is_file()
    print("Windows x64 entry points verified",flush=True)
    env=dict(os.environ,SKYEAR_NO_WINDOW='1',PYTHONDONTWRITEBYTECODE='1')
    env.pop("PYTHONPATH",None)
    subprocess.run([sys.executable,'-B','-u','start.py','--check'],env=env,cwd=app,check=True,timeout=170)
    marker=app/'runtime/packages/.installed'
    assert marker.read_text().strip()==(app/'runtime/libraries.sha256').read_text().strip()
    assert (app/'runtime/packages/torch/lib/torch_cpu.dll').stat().st_size>200000000
    assert (app/'runtime/packages/gradio/__init__.py').is_file()
    subprocess.run([sys.executable,'-B','-c','import start; start.install()'],env=env,cwd=app,check=True,timeout=4)
    print('Ready, first launch unpacking and second launch reuse tested. Linux host, native Windows DLL execution excluded.')
