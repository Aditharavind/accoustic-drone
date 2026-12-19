"""Check the 89 model files against the published HF inventory without extracting."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = json.loads((ROOT / "docs/model_inventory.json").read_text())


def check(name, read):
    for path, digest in EXPECTED.items():
        if hashlib.sha256(read(path)).hexdigest() != digest:
            raise ValueError(f"{name} differs at {path}")
    print(f"{name} verified all {len(EXPECTED)} model files", flush=True)


def package(path):
    def member(name):
        return "SkyEar360/" + name.removeprefix("app/")
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            prefix = "" if "app/whine.pt" in z.namelist() else "SkyEar360/"
            check(path.name, lambda key: z.read(member(key) if prefix else key))
    else:
        wanted = {member(key): key for key in EXPECTED}
        files = {}
        with tarfile.open(path, "r|gz") as archive:
            for f in archive:
                if f.name in wanted:
                    files[wanted[f.name]] = archive.extractfile(f).read()
                    if len(files) == len(wanted):
                        break
        check(path.name, files.__getitem__)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archives", type=Path, nargs="*")
    args = cli.parse_args()
    check("source", lambda key: (ROOT / key).read_bytes())
    for p in args.archives:
        package(p)
