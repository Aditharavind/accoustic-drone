"""Build repeatable archives from an offline runtime and the same application tree."""
import argparse,hashlib,os,sys,tarfile,zipfile,shutil,subprocess
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
def include(f):
    return not ({'__pycache__','.cache','.venv','calibrations','logs','settings','.git'} & set(f.parts)
                or f.name in ('direct_url.json','RECORD.tmp') or f.suffix in ('.pkt','.raw','.pyc','.key','.jsonl'))
def application(mode):
    for f in sorted((BASE/'app').rglob('*')):
        if not f.is_file():continue
        rel=f.relative_to(BASE/'app')
        if not include(rel) or 'runtime' in rel.parts:continue
        if mode=='windows' and (f.suffix=='.sh' or f.name in ('launch_local.py','README_LINUX.md')):continue
        if mode!='windows' and (f.suffix=='.bat' or rel.as_posix() in ('start.py','README_WINDOWS.txt')):continue
        yield f,Path('SkyEar360')/rel
def digest(f):
    with f.open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=['windows','x86_64','aarch64'])
    cli.add_argument('runtime',type=Path)
    cli.add_argument('destination',type=Path)
    cli.add_argument('--name',default=None,help='Optional custom archive filename (e.g. windows_v5.zip)')
    args=cli.parse_args()
    mode=args.mode
    win=mode=='windows'
    name=args.name or {'windows':'SkyEar8_Hybrid_Windows_x64.zip','x86_64':'SkyEar8_Hybrid_Ubuntu_x86_64.tar.gz','aarch64':'SkyEar8_Hybrid_Jetson_ARM64.tar.gz'}[mode]
    rt=args.runtime.resolve()
    target=args.destination.resolve()/name
    target.parent.mkdir(exist_ok=True,parents=True)
    part=target.with_suffix('.partial')
    assert rt.is_dir()
    if win:
        assert (rt/'python.exe').exists() and digest(rt/'libraries.zip')==(rt/'libraries.sha256').read_text().strip()
        with zipfile.ZipFile(part,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for f,k in application(mode):
                z.write(f,k.as_posix())
            for f in sorted(rt.iterdir()):
                if f.is_file() and include(f):
                    z.write(f,'SkyEar360/runtime/'+f.name,compress_type=zipfile.ZIP_STORED if f.suffix=='.zip' else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(part) as z:
            assert not z.testzip()
            assert len(z.namelist())==len(set(k.lower() for k in z.namelist()))
            assert z.read('SkyEar360/SkyEar360.bat').startswith(b'@echo off')
            for member in ('beam384.py','drone_bank.py','nf_tracker.py','bpf.json','bpf.py','lr_net.py','lr_net.pt','rotor_vote.py','hybrid.json','field.json','array_layout.py','field_model.py'):
                assert 'SkyEar360/'+member in z.namelist()
    else:
        assert (rt/'python/bin/python3').exists()
        (rt/'arch').write_text(mode+'\n')
        def scrub(meta):
            # Dependencies use module names like opentelemetry.logs and gradio.settings.
            # Apply the user-data exclusions only to app files, never installed wheels.
            if meta.name.startswith("SkyEar360/runtime/"):
                path=Path(meta.name)
                if "__pycache__" in path.parts or path.suffix==".pyc" or path.name=="direct_url.json":return None
            elif not include(Path(meta.name)):return None
            if '/torch/test/' in meta.name or '/torch/include/' in meta.name:return None
            meta.uid=meta.gid=0
            meta.uname=meta.gname='root'
            return meta
        with part.open('wb') as dst:
            gzip=subprocess.Popen(['gzip','-3','-n'],stdin=subprocess.PIPE,stdout=dst)
            with tarfile.open(mode='w|',fileobj=gzip.stdin) as t:
                for f,k in application(mode):t.add(f,k.as_posix(),filter=scrub)
                t.add(rt/'python','SkyEar360/runtime/python',filter=scrub)
                t.add(rt/'arch','SkyEar360/runtime/arch',filter=scrub)
            gzip.stdin.close()
            assert gzip.wait()==0
        subprocess.run(['gzip','-t',part],check=True)
    part.replace(target)
    line=digest(target)+'  '+target.name+'\n'
    target.with_name(target.name+'.sha256').write_bytes(line.encode('ascii'))
    print(line.strip())
if __name__=='__main__':main()
