# SkyEar 8 Hybrid offline

Use the Ubuntu package on x86-64 Linux or the Jetson package on ARM64 Linux. Both ship with Python 3.12, CPU dependencies, all model files and two simulated test recordings. Target Ubuntu 22.04 or newer with a desktop browser, at least 4 GB free storage for unpacking and temporary files, and a writable directory on a Linux filesystem. A Jetson Orin running Ubuntu 22.04 is the intended ARM64 target. ARM64 timing still needs testing on the board.

1. Extract the complete tar.gz using Archive Manager or `tar -xzf <archive>`. Enter the SkyEar360 folder.
2. Run `bash check_model.sh` before connecting equipment. The tests use a simulated rotor sound and a 60° azimuth, +20° elevation tone.
3. Run `bash run_ui.sh` and leave the terminal open. A browser opens on [this computer](http://127.0.0.1:7864). Press Ctrl+C in the terminal to close the app.
4. Close other array capture programs. Connect the three plates to the local Ethernet adapter. Set a free 192.168.0.x/24 address on that adapter. A8, B2 and C9 use .8, .2 and .9. Allow UDP audio on port 8088 on that trusted interface. The app handles control packets on port 8081.
5. Select **SkyEar 8 Hybrid**, **Live arrays** and **All active**. Enter measured air temperature and press **Start**. During live capture, press **Apply °C** after editing the value. Watch for LIVE and 3/3 OK. If load is too high, close other workloads. A missing decision is not evidence of a clear sky.

The monitor uses a local browser window. Inference remains on this computer and needs no cloud login, SSH, pip or GPU download. The array network is still required for live input. Test a known direction before using radar. The dial indicates the strongest harmonic sound relative to the saved forward direction. It cannot tell you the number of drones or range. Check alerts independently. Motors and music can interfere and faint drones can be missed. Coverage at 400 m has not been established.

Open **ARRAY LAYOUT** before capture. Enter the plate centres in metres and the yaw, tilt and roll of each plate in degrees. Preview and choose **Save for next run**, then restart capture. Verify angles using a known sound. Custom layouts use mathematical direction estimation. The additional DSP review requires factory geometry. Independent plate clocks prevent distance measurement from plate spacing.

Choose **SkyEar 8 BPF** for the new harmonic tracking preset. The curves show possible blade-pass frequencies over two seconds. The bars show eight harmonic orders. One machine can produce several tracks. A separate direction engine follows the strongest sound. ALARM INPUT indicates that BPF evidence is available for decisions. MONITOR indicates that another preset controls the alarm. FALLBACK indicates the earlier detector is running without BPF support.

**SkyEar 8 Field** tests a new fusion classifier trained with generator noise. Mark generator and drone + generator separately in the observer log.

The **SkyEar 8 Traffic** preset can filter additional noisy alerts and may delay or miss a real drone. The **SkyEar 8** preset selects the previous tested reference. Logs are saved in the local logs folder. If the demo fails, check that you extracted the right architecture and that there is enough free memory. Slow ARM boards may miss the half-second processing deadline.
