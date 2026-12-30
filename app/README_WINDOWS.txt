SkyEar360 | Windows x64 | SkyEar 8 Hybrid | Local CPU edition
Version 8.4.0

1. Copy the whole SkyEar8_Hybrid_Windows_x64.zip to the Windows PC.
   Use Extract All to a short, writable location, for example C:\SkyEar.
   Keep the entire SkyEar360 folder together. Do not launch inside the ZIP.
2. Double-click SkyEar360.bat. No Python, SSH, GPU, laptop or model download
   is needed. The first start unpacks libraries into runtime\packages.
   Allow at least 1.5 GB free after extracting the ZIP. Keep the console open.
   The monitor opens in an Edge or Chrome app window or your default browser.
   If it does not appear, visit http://127.0.0.1:7864 on that PC.
3. For a desktop shortcut, right-click SkyEar360.bat and choose Send to
   > Desktop (create shortcut) under Show more options.

Test without the microphone hardware

Double-click Check_model.bat. It loads the local hybrid detector and scores a
24-second synthetic recording of construction equipment with a rotor sound
added from 6 to 16 seconds. Expect PASS, 45 decisions, a first detection around
7.5 seconds and a cleared alert at the end. This checks software only.
The same scene is available under Live Monitor > Replay a sample > Rotor demo.
The rotor clip has only nine stored channels per board. It has no angles.
Check_model.bat also tests a separate synthetic 128-channel signal on each
of three plates. In Live Monitor > Replay a sample, choose Angle check.
Expect roughly 060 degrees and +20 degrees after warmup. This is a tone
for checking the radar, so a drone alarm is not required.
Press Stop and select Live arrays before a real test.

The check also runs the reference, Traffic, Field and BPF presets.

Blade-pass frequency tracking

Select SkyEar 8 BPF to use the new mathematical tracker in the alarm.
BPF TRACKS shows possible blade-pass frequencies. The curve shows two
seconds of pitch changes. Bars show the strength of harmonic orders
one through eight. Two tracks can come from one machine. A tracked
pitch alone does not identify a drone. The radar follows the strongest
sound, which may be different from either pitch.

ALARM INPUT means BPF scoring is available on the selected BPF preset.
MONITOR means a different preset controls the alarm. FALLBACK means
the BPF input is unavailable. Check all three plates and processor load.
The earlier model still runs when the tracker is unavailable.
Use an independent observer. Check for misses as well as false alarms.

Reading the instrument

SkyEar 8 Hybrid runs on this PC. It preserves the original detector's
alerts and can confirm extra alerts from repeated spectral evidence.
SkyEar 8 Traffic checks for additional acoustic support before accepting
a detection. It can delay or miss quiet drones. SkyEar 8 selects the
original detector for comparison. No login or remote computer is used.
An amber review notice is a separate acoustic cue. Verify it manually.
A strong, steady low-angle sound may produce a check-traffic warning.
That message leaves the main alert active. The Math score combines tonal
structure, pitch stability and coherence. It is not a probability.
The radar shows one dominant harmonic sound. Even during a drone alert,
a generator, vehicle or another sound may be louder than the drone.
The dot marks bearing only. It gives no distance.
Azimuth increases clockwise from your saved forward axis. Elevation is relative to the horizon.
The default outward faces are A8 at 0, B2 at 115 and C9 at 238 degrees.
Open ARRAY LAYOUT and enter each plate centre in metres. Enter yaw
clockwise from forward, upward tilt and roll in degrees. Preview and
choose Save for next run, then restart capture. Check with a known sound.
Custom layouts use the mathematical direction estimator. The original
DSP requires the factory profile. Spacing cannot measure range because
plate clocks are independent.

SkyEar 8 Field tests a new classifier with generator interference.
Use Observer log to mark generator alone and drone + generator separately.
Even a strong whine may come from a motor.
An unclear angle, heavy packet loss, processor overload or missing audio
blanks the marker. Two clean plates are needed for angles, three for
original DSP review. No orientation is implied by a blank display.

SkyEar 8 Hybrid

A sustained whine indicates three successive strong tone scores.
The combined model also checks changes over time, a traffic filter and
the original acoustic evidence. Motors and phone music can still cause
false alerts. Coverage at 400 m has not been demonstrated.

Enter the measured air temperature at the array before Start. The default
is 32 C. During live capture, enter a new value and press Apply C. Check
the value displayed on the dial. The supported range is -10 to 55 C.
There is no automatic sensor. Angles clear while the two acoustic engines
update. Recorded audio uses the starting value throughout the replay.
The Rotor demo uses reduced channels and does not calculate angles. Use
Angle check for a full synthetic plate test.

Live audio

* Connect the array Ethernet cable. Use a free address on 192.168.0.x with
  subnet mask 255.255.255.0. Boards use .8, .2 and .9. If Windows prompts,
  allow the receiver on your trusted array network. Keep the firewall on.
* Close other array receivers. The app handles UDP 8081 control and listens
  on UDP 8088. It does not change Windows adapter or firewall settings.
* Use SkyEar 8 Hybrid, This PC - CPU, Live arrays and All active. Press Start.
  Wait for 3/3 and OK. The model needs two seconds of usable audio and
  repeated evidence before the first alert.
* Use Observer log to mark confirmed changes, including traffic and flight
  intervals. Enter an independently measured distance if known.
* Stop capture before closing. SkyEar 8 logs decisions, acoustic evidence, angles and observer labels
  in logs\live_skyear8_*.jsonl and writes no raw microphone files.
* A quiet result can miss drones. Traffic can cause false alerts. The
  detection range at 400 metres has not been demonstrated. Keep an observer.

If startup fails, keep the error message. Check that the archive was extracted
completely and try a fresh writable folder with a short name. Do not copy the
batch files alone. The CPU runtime targets Windows 10 or 11 on x64 processors.
The packaged model and replay were tested on Linux. Final testing on Windows
with the physical microphone arrays is required.
