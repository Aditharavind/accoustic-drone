"""Portable Windows entry point. Expand the bundled Windows wheels locally on first run."""
from pathlib import Path
import hashlib, json, os, shutil, sys, tempfile, zipfile
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
os.environ.update(PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="3",
    OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="3", HF_HUB_OFFLINE="1",
    GRADIO_ANALYTICS_ENABLED="False", SKYEAR_NO_BROWSER="1", PORT="7864",
    MPLCONFIGDIR=str(ROOT/"settings"/"matplotlib"), NO_PROXY="127.0.0.1,localhost",
    no_proxy="127.0.0.1,localhost",PYTHONNOUSERSITE="1")
def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2<<20),b""):digest.update(chunk)
    return digest.hexdigest()
def install():
    archive=ROOT/"runtime"/"libraries.zip"
    selection=archive.parent/"packages"
    if not archive.is_file():
        raise RuntimeError("Please fully extract the SkyEar360 folder before launching.")
    expected=(archive.parent/"libraries.sha256").read_text().strip()
    marker=selection/".installed"
    if marker.exists() and marker.read_text().strip()==expected:return
    print("Preparing bundled CPU libraries. Leave this window open.",flush=True)
    if sha(archive)!=expected: raise RuntimeError("Incomplete libraries.zip. Extract the package again.")
    if selection.exists():
        raise RuntimeError("This folder has a different runtime. Extract the package into a new folder.")
    if shutil.disk_usage(ROOT).free<1500*1024*1024:
        raise RuntimeError("Please free at least 1.5 GB before opening the app.")
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp,zipfile.ZipFile(archive) as z:
        target=Path(tmp)/"p"
        for i,info in enumerate(z.infolist()):
            if i%3000==0:print(f"Unpacking {100*i//len(z.filelist)}%",flush=True)
            z.extract(info,target)
        (target/".installed").write_text(expected)
        target.replace(selection)
    print("Local setup complete.",flush=True)
def main():
    from open_window import existing,open_browser
    checking="--check" in sys.argv
    if not checking and existing(7864):
        open_browser(7864)
        return
    install()
    # Relaunch so Python sees the new packages path, including the isolated worker.
    import subprocess
    script="check_model.py" if checking else "app.py"
    result=subprocess.run([sys.executable,"-B","-u",str(ROOT/script)],cwd=ROOT)
    if result.returncode:
        print("Startup failed. See the message above. If a Microsoft C++ DLL is missing, see README_WINDOWS.txt.")
        sys.exit(1)
if __name__=="__main__":main()
