# SkyEar 8 Hybrid offline field trial

Each download includes the models, the runtime and two self-tests. Install only the one matching your device. The UI stays on localhost. The array still needs a local Ethernet connection. No cloud login, server connection or model download is required.

- **Windows x64** — Extract the complete ZIP to a fresh writable folder. Run `Check_model.bat` and then `SkyEar360.bat`.
- **Ubuntu x86-64 or Jetson ARM64** — Extract the matching tar.gz. Enter `SkyEar360`, run `bash check_model.sh`, then `bash run_ui.sh`. The ARM64 build is CPU-based. On-device Jetson performance has not been measured.

Choose **SkyEar 8 Hybrid** for the default. **SkyEar 8 Traffic** trades quiet-flight sensitivity for extra filtering, and **SkyEar 8** is the original tested reference. Enter the measured air temperature before starting. Choose **Live arrays** after running a demo. Confirm that all three boards report healthy audio.

A half-second update can use two seconds of overlapping audio. The radar shows the dominant harmonic source relative to A8. Vehicles, generators and phone audio can produce false alerts. The software can miss drones, especially faint ones. Independent confirmation is required. **Reliable 500 m coverage is unverified.**

[Architecture and measurements](https://github.com/Aditharavind/accoustic-drone) · [Model](https://huggingface.co/Aditharavind/SkyEar8) · [Training features](https://huggingface.co/datasets/Aditharavind/skyear360-drone-dataset)
