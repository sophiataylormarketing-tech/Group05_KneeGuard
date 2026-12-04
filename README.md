# KneeGuard — Group 05

KneeGuard counts and checks knee-bend exercise repetitions after knee surgery. It uses two motion sensors on the leg, a foot-pressure sensor and a camera.

> Teaching prototype. It is **not** a medical device. Do not use it to make clinical decisions.

## Quick start (new laptop, no hardware)

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip unzip
unzip Group05_KneeGuard.zip
cd Group05_KneeGuard
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q                 # expect: 25 passed
python src/run_live.py --mock       # synthetic demo; press SPACE at <= 80 deg, Q to stop
```

The sections below explain each step.

## What it does

- **Problem:** after knee surgery, a patient must do knee-bend exercises at home. The physiotherapist cannot see if the patient bends the knee far enough or puts too much weight on the foot.
- **Inputs:**
  - 2 motion sensors (IMUs): one on the thigh, one on the shank.
  - 1 foot-pressure sensor (FSR) under the heel.
  - 1 USB camera, at the side of the leg.
- **Output:**
  - A live screen with the knee angle, the foot load, the repetition (rep) count and coaching text.
  - A result for each rep: PASS or FAIL, with the reason.
  - Per session: a CSV file, a text report and a one-page PDF report.
  - A web dashboard for the physiotherapist.
- **Processing:** all processing is on the laptop (edge). No video is saved or sent.

## How it works

```
 Thigh IMU (BNO055 0x28) --+
 Shank IMU (BNO055 0x29) --+--> ESP32 --USB serial 50 Hz--> serial_reader --> kinematics -----> Butterworth --> IMU knee angle --+
 Foot FSR 406 (GPIO 4) ----+                                (every sample)    (quaternions)      filter                          |
                                                                                                                                  v
 USB camera --> LatestFrameReader --> RTMPose (vision_tracker) --> camera knee angle ---------------------------------> rep_state_machine
              (newest frame only)    hip / knee / ankle points     (cross-check)                                       (rules: rest, target,
                                                                                                                        ceiling, load, speed)
                                                                                                                                  |
                                       live screen (gui_overlay) <--------------------------------------------------------------+
                                       SQLite + CSV/TXT/PDF (storage, pdf_report) --> Flask dashboard (dashboard_app)
```

**Main measurement:** the knee angle comes from the two IMUs. The angle is the rotation between the thigh sensor and the shank sensor, measured from a straight-leg zero.

**Cross-check:** the camera gives a second knee angle, from the hip, knee and ankle points. The screen shows the difference between the two angles.

**Rules for one rep** (the values are set in `src/config.yaml`):

1. The rep starts when the knee bends above the rest limit (`rest_threshold_deg`, now 80°).
2. The rep is valid only if:
   - the knee reaches the target (`target_min_rom_deg`, now 100°),
   - the knee stays at or below the safe ceiling (`target_max_rom_deg`, now 110°),
   - the foot load stays at or below the limit (`max_weight_bearing_percent`),
   - the rep takes at least `min_rep_duration_sec`.
3. The rep ends when the knee returns to the rest limit or below.

The flags for a failed rep are SHALLOW_REP, OVER_CEILING, OVERLOAD and TOO_FAST.

## Hardware needed

| Part | Quantity | Notes |
|---|---|---|
| ESP32 board | 1 | Board model: **ESP32-D0WD-V3, revision 3.1**. The firmware uses GPIO 21 (SDA), GPIO 22 (SCL) and GPIO 4 (FSR). |
| Adafruit BNO055 IMU | 2 | Thigh: ADD pin to GND (address 0x28), on a mid-lateral thigh strap. Shank: ADD pin to 3.3 V (address 0x29), on the inner (medial) side of the shin bone. |
| FSR 406 force sensor | 1 | Under the heel, in the insole. Lead 1 to 3.3 V. Lead 2 to GPIO 4, with a 10 kΩ resistor to GND. |
| USB camera | 1 | Tested with a "PC-W3 Camera". Put it at the side of the operated leg, at knee height. |
| Laptop | 1 | Tested on Ubuntu 22.04.5 LTS, x86_64, CPU only (no GPU needed). |

The wiring of both IMUs is: VIN to 3.3 V, GND to GND, SDA to GPIO 21, SCL to GPIO 22, one ADD pin of sensor -->GND, 2nd IMU's ADD-->3V3. Do not connect INT, RST and BOOT.

**No hardware?** Use the synthetic mode (`--mock`). See "How to run the demo".

## Software / setup

Do these steps one time on a new laptop. They were tested on Ubuntu 22.04.5 LTS (x86_64) with Python 3.10.12: the project was unzipped into an empty folder and every command was run from this README.

1. Install the system packages:
   ```bash
   sudo apt update
   sudo apt install -y python3-venv python3-pip unzip
   ```
2. Unzip the project and go into it:
   ```bash
   unzip Group05_KneeGuard.zip
   cd Group05_KneeGuard
   ```
3. Make a virtual environment in the project folder, and turn it on:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
   The terminal prompt now starts with `(.venv)`.
4. Install the Python packages (exact versions). This step needs the internet:
   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```
   Upgrade pip first: the pip that comes with Ubuntu 22.04 (22.0.2) is old.
5. Check the installation (no hardware needed):
   ```bash
   python -m pytest -q
   ```
   Expected last line: `25 passed`.
6. The first camera run needs the internet. It downloads the RTMPose model files (about 37 MB) to `~/.cache/rtmlib`. Later runs work offline.
7. Optional: install `cloudflared` (tested with version 2026.11.1). It gives the dashboard a public HTTPS link. Without it, run the dashboard with `--no-tunnel`.
8. Hardware only: let your user read the USB serial port of the ESP32:
   ```bash
   sudo usermod -aG dialout $USER
   ```
   Then log out and log in again.
9. Hardware only:
   - Flash `src/firmware/esp32_kneeguard_bridge/esp32_kneeguard_bridge.ino` to the ESP32.
   - Use the ESP32 board package (version 3.3.12 is installed on the test laptop) and the Adafruit BNO055 and Adafruit Unified Sensor libraries (library versions: **TO FILL**).
   - The other sketches in `src/firmware/` are bench tests and are not needed to run the system.

**In every new terminal**, turn the virtual environment on again before you run a command:

```bash
cd Group05_KneeGuard
source .venv/bin/activate
```

## How to run

Run all commands from the project folder (`Group05_KneeGuard/`), with the virtual environment on (`source .venv/bin/activate`).

1. Connect the ESP32 and the USB camera.
2. Start the live monitor:
   ```bash
   python src/run_live.py              # finds the USB camera automatically
   python src/run_live.py --camera 2   # or give the camera number
   ```
   To list the cameras, run `python src/run_live.py --list-cameras`.
3. Calibrate, then start:
   1. Straighten the leg fully. Press **C** to set the IMU zero.
   2. Put no weight on the heel. Press **T** to zero the foot sensor.
   3. Optional: with a side camera view, press **V** to adjust the IMU to the camera. This keeps the straight-leg zero.
   4. Put the leg in the rest position (≤ 80°). Press **SPACE**, or click START EXERCISE. The start is locked while the angle is above the rest limit.
4. Do the reps. Each rep result appears on screen and goes into the database.
5. Press **Q** to stop. The CSV, text and PDF reports are saved in `data/sessions/` and `data/reports/`.
6. In a second terminal, start the physiotherapist dashboard:
   ```bash
   python src/run_dashboard.py --no-tunnel
   ```
   Open the link that `run_dashboard.py` prints, for example `http://127.0.0.1:5000`. Other devices on the same network use the LAN link it prints.

Other tools:

```bash
python src/view_session_data.py --list          # list all sessions
python src/view_session_data.py -s 3            # show session 3
python src/generate_pdf_report.py -s 3          # make the PDF report for session 3
python src/compare_pose_models.py --camera 2 --show --frames 600   # RTMPose and MediaPipe side by side
```

**Keys in the live monitor:**

| Key | Action |
|---|---|
| C | Set the IMU zero (leg straight) |
| T | Zero the foot sensor |
| V | Adjust the IMU to the camera angle (keeps the zero) |
| R | Reset the calibration |
| SPACE / S / Enter | Start or resume counting |
| P | Pause counting |
| I | Show or hide the exercise instructions |
| G | Show or hide the sensor placement guide |
| F | Change fullscreen on or off |
| Q / Esc | Stop and save |

## How to run the demo

The demo runs with no sensors. Synthetic data moves the knee from (rest − 10°) to (target + 5°), now 70° → 105°. The foot load stays at 20–60 % of the load limit, so the reps pass.

```bash
python src/run_live.py --mock
```

1. Press **SPACE** when the angle is 80° or less. The start is locked above the rest limit.
2. Watch the reps count up to 5. Rep 1 can fail as TOO_FAST, because the recording can start in the middle of a movement.
3. Press **Q**. Open the report in `data/sessions/`.
4. Optional: start the dashboard (`python src/run_dashboard.py --no-tunnel`) and open `http://127.0.0.1:5000`.
5. dashboard_api_key: ""          # empty: run_dashboard.py creates a key on first run. Never submit a real key.
An example result (from synthetic reps) is in `demo/example_output/`.

## How to run the tests

The tests need no hardware.

```bash
python -m pytest -q
```

Expected last line: `25 passed`. The saved output is in `tests/test_output.txt`.

## Configuration

All tunable values are in `src/config.yaml`. `src/config.example.yaml` is a safe copy. The most important values:

| Key | Now | What it does |
|---|---|---|
| `rest_threshold_deg` | 80 | A rep starts above this angle and ends at or below it. |
| `target_min_rom_deg` | 100 | The knee must reach this angle for a valid rep. |
| `target_max_rom_deg` | 110 | Safe ceiling. A rep above it is flagged OVER_CEILING and is invalid. |
| `max_weight_bearing_percent` | 70 | Foot-load limit. A rep above it is flagged OVERLOAD and is invalid. |
| `prescribed_reps` | 5 | The session is complete after this number of valid reps. |
| `min_rep_duration_sec` | 1.2 | A faster rep is flagged TOO_FAST. |
| `operated_leg` | right | The leg the camera measures. |
| `camera_index` | auto | `auto` uses the USB camera if it is connected. Or set a number. |
| `pose_model` / `rtm_mode` | rtmpose / lightweight | The camera model and its size. `balanced` is more accurate but slower. |
| `imu_filter_cutoff_hz` | 3.5 | Smoothing of the IMU angle. |
| `serial_port` | /dev/ttyUSB0 | The ESP32 port. The code also searches for the ESP32 if this port is not found. |
| `dashboard_host` | 0.0.0.0 | `0.0.0.0` lets other devices on the network open the dashboard. `127.0.0.1` allows this laptop only. |

Each session stores the prescription values it used. So a later change to `config.yaml` does not change the results of older sessions.

When the Cloudflare tunnel is on and `dashboard_api_key` is empty, `run_dashboard.py` writes a new key into `config.yaml`. This also removes the comments from `config.yaml`. `config.example.yaml` keeps them. Before you submit, set the key back to `""`.

## Limitations & safety

- This is a teaching prototype, not a medical device. The angle and load values are not clinically validated.
- The camera angle is correct only from a side view. From the front, a 2D camera cannot see the knee bend.
- The IMU angle depends on the straight-leg zero ([C]) and on sensors that do not move on the skin.
- Privacy: `run_live.py` keeps video frames in memory only. It does not save or send video. `compare_pose_models.py` saves video only with `--save-video`. The data stays on the laptop, unless you start the optional Cloudflare tunnel.

## Folder layout

```
Group05_KneeGuard/
|-- README.md             this file
|-- requirements.txt      exact Python packages
|-- report/               written report and figures
|-- src/                  run_live.py (entry point), other tools, kneeguard/ (modules),
|                         config.yaml, config.example.yaml, firmware/
|-- tests/                tests (no hardware) + test_output.txt
|-- data/                 created at run time: database, sessions, reports (empty in the zip)
|-- demo/                 screenshots, demo video, example output
|-- presentation/         slides (PDF + source)
+-- .venv/                created by setup (step 3). Do not put it in the zip.
```

To make the submission zip (without `.venv` and cache files), run this from the folder above `Group05_KneeGuard/`:

```bash
zip -r Group05_KneeGuard.zip Group05_KneeGuard -x "*/.venv/*" "*/__pycache__/*"
```

## Credits

- Group 05 — KneeGuard. Case study number:_04.
- Members: Atiq ur Rehman (2024_MC_05), Hasna Iftikhar(2024_MC_34).
- Credits: Rimaaz Chaudhry(help in setting the Vision based angle, suggest using the RTM instead of Mediapipe)
  - MediaPipe Pose (Google), as a comparison model
  - OpenCV, NumPy, SciPy, Flask, ReportLab
  - Adafruit BNO055 Arduino library
