"""Prepare a complete self-contained CPU runtime before invoking packaging/build.py."""
import hashlib,os,shutil,subprocess,sys,tarfile,tempfile,urllib.request,zipfile
from pathlib import Path
here=Path(__file__).resolve().parent
arch=sys.argv[1]
assert arch in ('windows','x86_64','aarch64')
base=Path('runtime-'+arch)
base.mkdir(exist_ok=False)
windows=arch=='windows'
if windows:
    url='https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip'
    sha='4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3'
else:
    url=f'https://releases.astral.sh/github/python-build-standalone/releases/download/20261211/cpython-3.12.16%2B20261211-{arch}-unknown-linux-gnu-install_only_stripped.tar.gz'
    sha={'x86_64':'cd332a11067f6b347839bc5f88a350b0bc00437a1e1db7629d66e03a7d4fba56','aarch64':'f6ef16a71467610f47734e0621aaf4e7d3ea14e8000ca62999e43a02e25065a0'}[arch]
with tempfile.TemporaryDirectory() as tmp:
    top=Path(tmp)
    archive=top/'python.bundle'
    subprocess.run(['curl.exe' if os.name=='nt' else 'curl','-fLsS','--retry','3',url,'-o',str(archive)],check=True)
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==sha
    if windows:
        with zipfile.ZipFile(archive) as z:z.extractall(base)
        (base/'python312._pth').write_text('python312.zip\n.\npackages\n..\n..\\code\nimport site\n')
        dest=top/'site'
        packages=['-r',str(here/'windows.lock'),'--no-deps']
    else:
        with tarfile.open(archive) as t:t.extractall(base,filter='data')
        dest=base/'python/lib/python3.12/site-packages'
        packages=['-r',str(here/'linux.lock'),'--no-deps']
    plat='x86_64-pc-windows-msvc' if windows else arch+'-manylinux_2_35'
    cmd=['uv','pip','install','--no-progress','--python-version','3.12','--python-platform',plat,'--only-binary=:all:','--link-mode','copy']
    subprocess.run(cmd+['--torch-backend','cpu','--target',str(dest),*packages],check=True)
    if windows:
        crt=top/'crt'
        subprocess.run(cmd+['--target',str(crt),'--no-deps','msvc-runtime==14.51.36231'],check=True)
        for f in crt.glob('*.dll'):shutil.copy(f,base/f.name)
        assert (base/'msvcp140_atomic_wait.dll').exists()
        with zipfile.ZipFile(base/'libraries.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for f in sorted(dest.rglob('*')):
                k=f.relative_to(dest).as_posix()
                if f.is_file() and not k.startswith(('torch/test/','torch/include/','Scripts/','bin/')) and '__pycache__' not in k:
                    z.write(f,k)
        with (base/'libraries.zip').open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        (base/'libraries.sha256').write_text(digest+'\n')
