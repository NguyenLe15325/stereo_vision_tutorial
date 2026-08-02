# Raspberry Pi Stereo Vision Tutorial

**Depth estimation using two CSI ribbon-cable cameras on a Raspberry Pi 5.**

A step-by-step tutorial that takes you from raw camera feeds to real-time depth maps. Each script teaches exactly one concept and validates everything before proceeding.

---

## Results Gallery

These images show example outputs from the stereo pipeline and are useful as visual references while you tune calibration and depth settings.

### Example outputs

![Stereo camera mount](results/mount.png)

![Sample depth result 1](results/result1.png)

![Sample depth result 2](results/result2.png)

### What to look for

A good stereo result typically has:
- clear object boundaries
- consistent depth across the scene
- minimal noisy speckles or random artifacts
- a sensible separation between foreground and background objects

If a result looks poor, the most common causes are camera misalignment, weak calibration, low-texture scenes, or suboptimal tuning parameters.

---

## Hardware Requirements

| Item | Notes |
|---|---|
| Raspberry Pi 5 (4GB or 8GB) | Has two CSI camera ports (CAM0, CAM1) |
| 2× Raspberry Pi Camera Module v2 or v3 | Connected via ribbon cables |
| 2× FPC adapter cables | Pi 5 uses 22-pin mini connectors (15→22 pin adapters) |
| Rigid stereo mount | 3D-printed bracket or aluminum bar, 60–120mm baseline |
| Checkerboard pattern | 7×5 inner corners, 8mm squares, printed or displayed (modify size in stereo_ultis.py) |

### Mounting — This Matters A Lot

> **Your cameras MUST be rigidly mounted, perfectly horizontal, and parallel.**
> Even 1mm of shift or 0.5° of rotation will ruin your depth map.
> Use a rigid bar or 3D-printed bracket. **Do not use tape or velcro.**

### Quick Check

```bash
# Verify both cameras are detected
rpicam-hello --list-cameras
# You should see: 0 and 1
```

---

## Software Setup

```bash
# Create a venv WITH access to system packages (required for picamera2)
python3 -m venv --system-site-packages .venv
source .venv/bin/activate

# Install OpenCV and numpy
pip install -r requirements.txt
```

> **If you already have a venv without system-site-packages:**
> Edit `.venv/pyvenv.cfg` and change `include-system-site-packages = false` to `true`.

---

## The Pipeline — Run These In Order

```
Step 00 → Test cameras work
Step 01 → Capture checkerboard images
Step 02 → Calibrate each camera individually
Step 03 → Stereo calibration (find relationship between cameras)
Step 04 → Verify rectification visually
Step 05 → Tune depth parameters interactively
Step 06 → Real-time depth map
```

### Step 0: Test Cameras

```bash
python 00_test_cameras.py
```

Shows both camera feeds side-by-side. If you see two feeds, you're good. Press `q` to quit.

### Step 1: Capture Calibration Images

```bash
python 01_capture_calibration.py
```

Hold a checkerboard pattern in front of both cameras. Green overlay = board detected. Press `SPACE` to save a pair. **Capture 20–30 pairs** from different angles and distances.

**Tips:**
- Tilt and rotate the board
- Move it close, medium, and far
- Cover all regions of the frame, especially corners
- Keep the board flat — no bending

### Step 2: Individual Camera Calibration

```bash
python 02_calibrate_single.py
```

Processes the captured images and calibrates each camera independently. Prints per-image reprojection error so you can identify bad captures. Saves results to `calibration_data/`.

**Quality guide:**
- RMS < 0.5 → ★★★ Excellent
- RMS < 1.0 → ★★ Good
- RMS > 1.0 → ★ Poor — recapture images

### Step 3: Stereo Calibration

```bash
python 03_calibrate_stereo.py
```

Finds the rotation (R) and translation (T) between cameras, computes rectification maps. These maps are pre-computed lookup tables that make runtime rectification very fast.

**Quality guide:**
- Stereo RMS < 0.5 → Excellent
- Stereo RMS < 1.0 → Good
- Stereo RMS > 1.0 → Re-mount cameras more rigidly and recalibrate

### Step 4: Verify Rectification

```bash
python 04_verify_rectification.py
```

Shows original vs. rectified images with horizontal colored lines. If the same object appears on the same line in both left and right images, your calibration is working.

### Step 5: Tune Depth Parameters

```bash
python 05_tune_depth.py
```

**This is where you escape "tuning hell."** Interactive trackbars let you adjust every SGBM parameter and see the effect in real-time. Press `s` to save your tuned parameters, `r` to reset to defaults.

| Parameter | What It Does |
|---|---|
| numDisparities | Depth search range. Higher = closer objects detected |
| blockSize | Matching window size. Higher = smoother but less detail |
| uniquenessRatio | Match confidence threshold. Higher = fewer false matches |
| speckleWindowSize | Noise blob filter size. Higher = more aggressive filtering |
| speckleRange | Max disparity variation in a blob |
| disp12MaxDiff | Left-right consistency. -1 to disable |

### Step 6: Live Depth Map

```bash
python 06_live_depth.py
```

The final product. Runs the complete pipeline in real-time: capture → rectify → stereo match → depth colormap. Click on the depth map to print estimated distance.

---

## File Structure

```
stereo_vision_tutorial/
├── README.md                    ← You are here
├── requirements.txt             ← Dependencies
├── stereo_utils.py              ← Shared helpers (camera init, calibration I/O)
├── 00_test_cameras.py           ← Verify cameras
├── 01_capture_calibration.py    ← Capture checkerboard pairs
├── 02_calibrate_single.py       ← Individual camera calibration
├── 03_calibrate_stereo.py       ← Stereo calibration + rectification
├── 04_verify_rectification.py   ← Visual sanity check
├── 05_tune_depth.py             ← Interactive SGBM tuner
├── 06_live_depth.py             ← Real-time depth output
├── images/                      ← Created by Step 01
├── calibration_data/            ← Created by Steps 02-03
└── depth_params.json             ← Created by Step 05
```

---

## Troubleshooting

### "picamera2 not found"
```bash
sudo apt install python3-picamera2
```

### Only one camera detected
1. Re-seat both ribbon cables (silver contacts face inward on Pi 5)
2. Try swapping cables to rule out a bad cable
3. Run `rpicam-hello --list-cameras` to verify

### Calibration RMS error is too high (> 1.0)
- Print the checkerboard on a **flat, rigid** surface (not curled paper)
- Ensure good, even lighting (no harsh shadows on the board)
- Remove bad image pairs and re-run calibration
- Capture more pairs from different angles

### Depth map looks like garbage / all noise
1. Run Step 04 first — verify rectification is actually working
2. Re-run Step 05 — start with defaults (`r` key) and adjust gradually
3. Start with `numDisparities=64`, `blockSize=9` — these are conservative
4. Increase `speckleWindowSize` to filter more noise
5. Make sure your scene has **texture** — stereo matching fails on blank walls

### Low FPS
- Default 640×480 should give ~10-15 FPS on Pi 5
- Reduce `numDisparities` for faster matching
- Use `StereoBM` instead of `StereoSGBM` for speed (lower quality)

---

## Theory Quick-Reference

### The Depth Formula

```
Depth = (focal_length × baseline) / disparity
```

- **focal_length**: From calibration (K matrix), in pixels
- **baseline**: Physical distance between camera centers, in meters
- **disparity**: Horizontal pixel shift between left and right views

### What Each Calibration Step Produces

| Step | Output | What It Means |
|---|---|---|
| Individual calibration | K matrix | Focal length + lens center |
| Individual calibration | Distortion coefficients | How the lens warps the image |
| Stereo calibration | R, T | Rotation + translation between cameras |
| Stereo calibration | E, F | Mathematical encoding of the stereo geometry |
| Rectification | R1, R2, P1, P2 | Transforms to align both views |
| Rectification | Q matrix | Converts disparity pixels → 3D coordinates |
| Rectification | Remap tables | Pre-computed fast lookup for warping frames |

---

## Swapping Left/Right Cameras

If your cameras are physically swapped (left is on right port, etc.), the simplest fix is to swap the ribbon cables on the Pi. Alternatively, change `Picamera2(0)` and `Picamera2(1)` in `stereo_utils.py`.

---

## License

MIT — do whatever you want with this code.
