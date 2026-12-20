# SkyEar 8.3 offline field trial

Each download includes the models, the runtime and two self-tests. Install only the one matching your device. The UI stays on localhost. The array still needs a local Ethernet connection. No cloud login, server connection or model download is required.

- **Windows x64** — Extract the complete ZIP to a fresh writable folder. Run `Check_model.bat` and then `SkyEar360.bat`.
- **Ubuntu x86-64 or Jetson ARM64** — Extract the matching tar.gz. Enter `SkyEar360`, run `bash check_model.sh`, then `bash run_ui.sh`. The ARM64 build is CPU-based. On-device Jetson performance has not been measured.

Open **ARRAY LAYOUT** and enter the measured centre, yaw, tilt and roll for each plate. Preview, save and restart capture. Check a known sound before using the bearing. Custom layouts use the mathematical estimator. The original DSP requires the factory mounting.

**SkyEar 8 Field** is an experimental fusion model trained with generator and motor interference. Both Hybrid and Field log their decisions together. During the trial, mark generator-only periods and drone + generator passes separately with verified distances. A recurring low bearing prompts a source check and leaves alerts active.

Choose **SkyEar 8 Hybrid** for the default. **SkyEar 8 Traffic** trades quiet-flight sensitivity for extra filtering, and **SkyEar 8** is the original tested reference. Enter the measured air temperature before starting. Choose **Live arrays** after running a demo. Confirm that all three boards report healthy audio.

A half-second update can use two seconds of overlapping audio. The radar shows the dominant harmonic source relative to the configured forward direction. Vehicles, generators and phone audio can produce false alerts. The software can miss drones, especially faint ones. Independent confirmation is required. **Reliable 400 m coverage is unverified.**

[Architecture and measurements](https://github.com/Aditharavind/accoustic-drone) · [Model](https://huggingface.co/Aditharavind/SkyEar8) · [Training features](https://huggingface.co/datasets/Aditharavind/skyear360-drone-dataset)
