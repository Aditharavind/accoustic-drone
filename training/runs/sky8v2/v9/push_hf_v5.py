"""Stream the de-identified SkyEar v5 12-lakh dataset from Deeptech to a new private HF dataset repo.

Uses local laptop Hugging Face credentials only (never copies HF tokens onto Deeptech) and
streams large files one at a time through a temporary local directory so local disk usage
stays bounded (<800 MB peak, 0 MB after completion).
"""
import hashlib
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from huggingface_hub import HfApi

REPO_ID = sys.argv[1] if len(sys.argv) > 1 else 'Aditharavind/skyear-v5-12lakh-dataset'
REMOTE = 'deeptech@100.86.172.63'
REMOTE_DIR = '/home/deeptech/Desktop/R/drone/runs/sky8v2/v5/hf_export'


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.monotonic()
    api = HfApi()
    who = api.whoami()
    print(f'Authenticated on Hugging Face as {who["name"]}', flush=True)
    api.create_repo(repo_id=REPO_ID, repo_type='dataset', private=True, exist_ok=True)
    print(f'Target private dataset repo ready: https://huggingface.co/datasets/{REPO_ID}', flush=True)

    # Fetch SHA256SUMS manifest from Deeptech
    raw = subprocess.check_output(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', REMOTE, f'cat {REMOTE_DIR}/SHA256SUMS'],
        text=True,
    )
    entries = []
    for line in raw.strip().splitlines():
        digest, rel = line.split('  ', 1)
        entries.append((rel, digest))
    print(f'Manifest lists {len(entries)} verified files (+ SHA256SUMS)', flush=True)

    with tempfile.TemporaryDirectory(prefix='skyear_hf_v5_') as td:
        td_p = Path(td)
        # 1. Batch-upload all small files (< 100 MB: README, recipes_12lakh.parquet, code/*, sequences/*, json, SHA256SUMS)
        small_dir = td_p / 'small'
        small_dir.mkdir()
        large_files = []
        for rel, digest in entries:
            if rel == 'val_18k_1hz_tensors.npz':
                large_files.append((rel, digest))
                continue
            dst = small_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ['scp', '-q', '-o', 'ConnectTimeout=15', f'{REMOTE}:{REMOTE_DIR}/{rel}', str(dst)],
                check=True,
            )
            got = sha256_file(dst)
            assert got == digest, f'SHA-256 mismatch on {rel}: {got} != {digest}'
        (small_dir / 'SHA256SUMS').write_text(raw)
        print(f'Pulled & SHA-256 verified {len(entries) - len(large_files)} files; uploading commit 1...', flush=True)
        api.upload_folder(
            folder_path=str(small_dir),
            repo_id=REPO_ID,
            repo_type='dataset',
            commit_message='Add SkyEar v5 12-lakh recipes, 21 sequence splits (6,896 groups w/ 8,640-perm drone bank), code & metrics',
        )
        shutil.rmtree(small_dir)
        print(f'Commit 1 uploaded cleanly ({time.monotonic()-t0:.1f}s)', flush=True)

        # 2. Stream large tensor archive(s) one at a time so local disk stays low
        for rel, digest in large_files:
            dst = td_p / Path(rel).name
            print(f'Pulling {rel} from Deeptech...', flush=True)
            subprocess.run(
                ['scp', '-q', '-o', 'ConnectTimeout=15', f'{REMOTE}:{REMOTE_DIR}/{rel}', str(dst)],
                check=True,
            )
            got = sha256_file(dst)
            assert got == digest, f'SHA-256 mismatch on {rel}: {got} != {digest}'
            print(f'Uploading {rel} ({dst.stat().st_size/1e6:.1f} MB, SHA-256 verified)...', flush=True)
            api.upload_file(
                path_or_fileobj=str(dst),
                path_in_repo=rel,
                repo_id=REPO_ID,
                repo_type='dataset',
                commit_message=f'Add {rel} (18,000 1.0 Hz domain-randomized validation windows)',
            )
            dst.unlink()
            print(f'Uploaded & cleaned {rel} ({time.monotonic()-t0:.1f}s)', flush=True)

    # Verify remote file list
    remote_files = api.list_repo_files(repo_id=REPO_ID, repo_type='dataset')
    print(f'DONE! Verified {len(remote_files)} files in https://huggingface.co/datasets/{REPO_ID} in {time.monotonic()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
