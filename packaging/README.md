# Build a standalone archive

Build from the repository root using Python 3.12 and a clean checkout. The build host needs internet access for Python and wheel downloads. Each finished package contains an offline runtime and the models. The live Ethernet link is for the three microphone arrays.

```bash
python -m pip install uv==0.13.15
python packaging/runtime.py x86_64
python packaging/build.py x86_64 runtime-x86_64 output
```

Replace each occurrence of `x86_64`, including the runtime directory suffix, with the target. Use Linux for both Linux builds and Windows for the native Windows check. Each runtime directory must be new. Use `python` bound to 3.12, keep Python assertions enabled and allow several GB of scratch space.

| Target | Runtime | Check after extracting the archive |
| --- | --- | --- |
| `windows` | x64 embedded CPython, packaged CPU wheels and C++ libraries | `Check_model.bat` |
| `x86_64` | standalone CPython on x86-64 Linux | `bash check_model.sh` |
| `aarch64` | standalone CPython on ARM64 Linux, CPU inference | `bash check_model.sh` on the Jetson |

`runtime.py` verifies the CPython archive and installs the pinned platform dependencies. `build.py` adds app files, omits local data, tests archive integrity and creates a SHA-256 sidecar. Preserve binary and text bytes under `app/`. The worker checks their release manifest. Windows unpacks the included libraries on first launch. No pip install runs on the field device.

Use `sha256sum -c <archive>.sha256` on Linux or compare `Get-FileHash <archive> -Algorithm SHA256` with the sidecar on Windows. The [manual workflow](../.github/workflows/release.yml) checks the actual extracted application on Windows and Ubuntu x86-64 and checks ARM64 executable format on a Linux build host. The cross-build still requires on-device validation. For a new release, create a draft and update the workflow tag and download links before dispatch. The workflow updates matching assets only while the release remains a draft.

Run `python tests/test_fusion.py` from the repository root with the training packages installed. The extra Linux-host test `tests/check_windows_archive.py` exercises unpacking and model logic with the host interpreter. Final Windows verification uses the embedded interpreter in the native workflow.

After attaching the assets, dispatch [Check released desktop UI](../.github/workflows/verify.yml) with the release tag. It checks each desktop SHA-256 file, compares the 95 inference files against the model inventory, starts the real launcher and checks the local UI configuration. Run `python tests/check_release.py <archive>` separately to verify the same inventory inside the Jetson tarball or Hugging Face ZIP.
