# SkyEar 9 (`9.9.0` · Final v1) — Local Project Context & Complete Change Log

**Last updated:** 2026-12-24  
**Local repo:** `/home/adith/Desktop/accoustic-drone` (branch `main`)  
**Laptop live runtime:** `/home/adith/Desktop/SkyEar360_inference/`  
**Final offline packages:** `/home/adith/Desktop/SkyEar_Final_v1/` (`windows_final_v1.zip`, `ubuntu_final_v1.tar.gz`, `jetson_final_v1.tar.gz`, `README_INSTALL.md`, `.sha256` sidecars)  
**Training server (`deeptech`):** `ssh deeptech@100.86.172.63` (`~/Desktop/R/drone`, `CONTEXT.md` Sections 1–41)  
**Private 12-lakh HF dataset:** https://huggingface.co/datasets/Aditharavind/skyear-v5-12lakh-dataset (37 files, 777.3 MB, zero raw private audio, all SHA-256 verified)

---

## 1. Architecture Summary (SkyEar 9 · `9.9.0`)

1. **12-Lakh (1,200,000) Physically Domain-Randomized `LRNet v4` (`app/lr_net.py`, `app/lr_net.pt`):**
   - `389,359`-parameter (~1.6 MB) Residual SE-1D spectral-harmonic CNN on native **1.0 Hz `[10, 1536]`** tensors (`ch 8` narrowband line sharpness, `ch 9` inter-plate far-field spread) + 8 Hz `[6, 768]` broadband tensors, 216-pitch 1.0 Hz comb (`44–259 Hz`), 108-pitch 8 Hz FPV comb (`72–928 Hz`), and 4 multi-task heads (`lr_drone`, `lr_gen`, `lr_nuis`, `lr_far`).
   - Trained online on Deeptech RTX PRO 6000 GPU across **400,000 unique never-repeated triples = 1,200,000 windows** (ISO 9613-1 up to 500 m, two-ray ground multipath, turbulence, uncorrelated 1/f² wind, per-plate EQ/gain jitter, heavy octocopters/quads/FPVs, generators, speaker-disjoint LibriSpeech speech/crowds, fold-disjoint UrbanSound8K & ESC-50, vehicles, bare `check_2[0:15s]`).
   - SHA-256 `app/lr_net.pt`: `43839ec58a5d3e527464dfea4a55d4fa6eef9bcdb6e8c1152d4ca9b17b752f6b`.
2. **Parametric 8,640-Permutation Multi-Drone Math Engine (`app/drone_bank.py`, pure NumPy, `~2.4 ms` CPU):**
   - Evaluates **8,640 drone hypotheses** (`480` fundamentals across `heavy 42–95 Hz`, `quad 95–235 Hz`, `mini 235–460 Hz`, `fpv 460–944 Hz` × `3` blade counts `B ∈ {2, 3, 4}` shaft subharmonics × `3` ISO 9613-1 range tilts `near`/`mid`/`far500` × `2` rotor beat widths) on standard, generator-peeled, and 128-mic coherent spectra.
   - Emits `18` deterministic features (`N_FEATURES = 120` in `app/bpf.py`, `N_JOINT = 153` in `app/rotor_vote.py`), used by **101 tree splits** in Expert B + `bk_far` (`+0.0574`) in Expert A, plus live `drone_bank_match` telemetry.
   - SHA-256 `app/bpf.json`: `4d937732d5bcf32755551b6f6fd85f16b51732c8d39281f1d0794836a3b695cf`.
   - Frozen `app/release/manifest.sha256` (`d6593d4d31fb392d113ccd460840d453db36d9b5bf7f71054d4432418502b51d`) completely untouched.
3. **Wideband Off-Axis 384-Mic Steered Beamformer (`app/beam384.py`):**
   - Scans a 25-direction hemisphere grid across **`50–3,800 Hz`** (`DECIM = 2`, 24 subbands, exact `int16 → int32` decimation, `2.0 dB` trigger margin) so off-axis `400+ Hz` drones keep up to 9 harmonics instead of getting cancelled by broadside `ch0` above ~800 Hz, while strictly ignoring `> 3.8–4.4 kHz` / ultrasonic noise.
4. **Integrated Rank-3 SVD Spatial Noise Filter & 4-State Kalman 3D Tracker (`app/nf_tracker.py`, from Simulink NF v3):**
   - Per-plate Rank-3 SVD spatial subspace cancellation (`300–4,400 Hz`, 16 Hz subbands, strictly capped at `4.4 kHz` so `20–22 kHz` noise cannot trigger), 2 s memory map, 4-state Kalman tracker (`5°` grid on x86-64 PC, `10°` on ARM64 Jetson, 3 s coasting), and layout-keyed persistent site profile (`settings/nf_site_profile.npz`) controlled via UI **Learn site (15 s)** and **Clear site** buttons (`LEARN_ID = 5`).
5. **UI Presets (`app/presence_client.py`, `app/presence_worker.py`, `app/app.py`):**
   - **`SkyEar BPF v2` (recommended):** combines `SkyEar 8 BPF` with 2-hop confirmed SVD/Kalman spatial alarms (gated by `nf_site_learned`, `nf_novelty >= 1.5`, `nf_confidence >= 0.50`, `lr_drone_score > -3.5`), logging `bpf_v2_present` and `bpf_v2_spatial_added`.
   - **`SkyEar 8 BPF`:** strict neural + BPF + 8,640-perm bank alarm mode (`NFTracker` upgrades radar & amber review only).
   - **`SkyEar 8 Hybrid`**, **`SkyEar 8 Traffic`**, **`SkyEar 8 Field`**, **`SkyEar 8`**: all preserved and logged in parallel.
6. **Array Layout Presets (`app/array_layout.py`):**
   - Added **`Preset: C9=0° / B2=120° / A8=240° (Simulink rig)`** matching the physical Dec 17 / Simulink stand (fixing the `A8 ↔ C9` swap vs SkyEar's factory layout `A8=0° / B2=115° / C9=238°`).

---

## 2. Verified Benchmark Results

### A. All 10 Held-Out Simulated Test Suites (`1,720` scenes, `46,440` windows verified @ `0.0` parity diff)
Format: `control FP / faint credited / strong credited` (`docs/bpf_results.json`):
- **TOTAL (all 1,720 scenes):** Ref `269/139/467`, Hybrid `303/180/521` → **SkyEar 9 BPF `67/334/856`** (**FP −78% (`3.89%` vs `17.6%`)**, faint **+86%**, strong **+64%**).
- **Official 500 m urban (`range500`, 240):** Hybrid `32/2/38` → **`9/18/94`** (**FP −72%**, faint **9.0×**, strong **2.47×**).
- **400 m (`field400/range400`, 240):** Hybrid `30/9/49` → **`4/28/99`** (**FP −87%**, faint **3.11×**, strong **2.02×**).
- **Speech & crowds (`speech_crowd`, 100):** Hybrid `27/28/36` → **`2/29/57`** (**FP −93%**).
- **Generator (`confirm/generator`, 120):** Hybrid `49/33/48` → **`5/52/89`** (**FP −90%**, strong **+85%**).

### B. Real Multi-Array Field Recordings
- **All 41 real archived sessions (`SkyEar 8 BPF`):** **13/15 real backgrounds 0 FP** (4/4 Dec 7 backgrounds, Dec 17 generator `R001` `0/62`, 8/8 Dec 4–5 backgrounds) and **22/26 real flights detected** (7/9 Dec 17 loud-generator flights; Dec 7 `0003` 32 s faster than Hybrid).
- **Real Dec 17 3×128-ch `.pkt` recordings (`app/nf_tracker.py`, 15 s learned on `R001`):** `R002` **57.4%**, `R004` **71.8%**, `R008` **47.6%**, **`R009` 65.0%**, `R010` **92.9%**, **`R012` 64.5%** (`42–59 ms`/hop; `R001_tail` gated by `lr_drone_score > -3.5` in `SkyEar BPF v2`).
- **Hardware note:** Current LS8026F firmware streams `16 kHz / 16-bit` (`4,000 pkts/s × 4 samples × 128 mics`). `48 kHz / 24-bit` requires flashing vendor firmware.

---

## 3. Jetson Orin Nano Super Configuration (`jetson@192.168.20.11` / `jetson.local`)

- **Live CPU-deadline fix (`app/run_ui.sh`, `app/presence_worker.py`, `app/acoustics.py`, `app/beam384.py`):**
  - Root cause of `557–576 ms` live failure on Dec 22: `25W` (`1.344 GHz` cap), legacy `OriginalDSP` (`260–380 ms` + 3 threads), `OMP_NUM_THREADS=3` contention (`torch threads=1` is identical at `127.2 ms`), and cold-start hop-4 lag.
  - Fix dropped live 384-ch Jetson latency from **`557–576 ms` (FAIL)** to **`211.8 ms` median (`max 226.9 ms`)** on `SkyEar 8 BPF` and **`207.6 ms` median** on `Hybrid` (zero timeouts).
- **System setup on `192.168.20.11`:**
  - Hostname `jetson` + mDNS (`systemd-resolved` `MulticastDNS=yes` + NM `connection.mdns=2`) → **`http://jetson.local:7864`** (`HTTP 200` verified over Ethernet).
  - Static Ethernet IP `192.168.20.11/24` (note: add secondary `192.168.0.50/24` on `enP8p1s0` if sharing one switch with arrays `192.168.0.8/.2/.9`).
  - Enabled `skyear-jetson-clocks.service` (`1.728 GHz` on boot), `/etc/sysctl.d/99-skyear-udp.conf` (`rmem_max=16 MB`), and `skyear-ui.service` (auto-starts `0.0.0.0:7864` on boot from `/home/jetson/Desktop/SkyEar360`).

---

## 4. Final Verified `Final v1` Packages (`/home/adith/Desktop/SkyEar_Final_v1/`)

- **Local tests:** **26/26 unit tests passing** (`6.82 s`), `app/check_model.py` PASS (**42.7 ms BPF / 63.0 ms total** + `SkyEar BPF v2` verified on all 45 windows), **100/100 model files** verified (`docs/model_inventory.json`).
- `windows_final_v1.zip` (308 MB): `1524994aeff3ff6f3dbc4b536ca8ef56ee9a7e8d00f794b7234ae1e0f7b5e694`
- `ubuntu_final_v1.tar.gz` (410 MB): `3b9c42a2185b777860fcea0d18243526e63c684ea6aa27e559c7413539910649`
- `jetson_final_v1.tar.gz` (353 MB): `1dd4169df928b0fa901a14483b91b3772357d41b62f57c2989abdc1add719c89`
- `README_INSTALL.md`: Complete offline install & live usage guide for Windows, Ubuntu, and Jetson.
