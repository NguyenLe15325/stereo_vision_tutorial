"""
stereo_utils.py — Shared utilities for the stereo vision tutorial.

This module contains all shared constants, camera initialization,
calibration I/O, SGBM helpers, and performance-optimized capture.
"""

import sys
import os
import json
import numpy as np
import threading
import time

# ── Display fix for Raspberry Pi ─────────────────────────────────────
if "DISPLAY" not in os.environ:
    os.environ["DISPLAY"] = ":0"

import cv2


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CONSTANTS — Change these to match YOUR checkerboard and setup
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CHECKERBOARD = (7, 5)       # Inner corners: (columns, rows)
                            # 7x5 = fewer corners but BIGGER squares on phone screens
                            # If you're printing on paper, you can use (9, 6) instead
SQUARE_SIZE  = 0.008        # Square size in meters (8 mm on phone)
                            # ↑ MEASURE THIS on your actual display/printout with a ruler!
                            #   If displaying on phone, squares will be smaller.
                            #   Example: 15mm on phone → set to 0.015

IMAGE_DIR    = "images"                         # Where calibration images are saved
CALIB_DIR    = "calibration_data"               # Where calibration results go
STEREO_FILE  = os.path.join(CALIB_DIR, "stereo_params.npz")
SGBM_FILE    = "sgbm_params.json"

DEFAULT_SIZE = (640, 480)   # Camera resolution (width, height)

# Check for WLS filter availability (opencv-contrib)
try:
    import cv2.ximgproc
    HAS_WLS = True
except ImportError:
    HAS_WLS = False

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CAMERA INITIALIZATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def init_stereo_cameras(size=DEFAULT_SIZE):
    """
    Initialize both CSI cameras via picamera2.

    Camera 0 = LEFT, Camera 1 = RIGHT.
    If your cameras are swapped, just swap the ribbon cables on the Pi.

    Returns: (cam_left, cam_right) — both started and ready.
    """
    try:
        from picamera2 import Picamera2
    except ImportError:
        print("=" * 60)
        print("ERROR: picamera2 is not installed.")
        print("=" * 60)
        print()
        print("This tutorial requires a Raspberry Pi with picamera2.")
        print("On Raspberry Pi OS (Bookworm), it's pre-installed.")
        print("If missing, run: sudo apt install python3-picamera2")
        sys.exit(1)

    try:
        cam_left  = Picamera2(0)
        cam_right = Picamera2(1)
    except RuntimeError as e:
        print("=" * 60)
        print("ERROR: Could not open both cameras.")
        print("=" * 60)
        print(f"Details: {e}")
        print()
        print("Troubleshooting:")
        print("  1. Are BOTH ribbon cables firmly seated? (silver contacts face inward)")
        print("  2. Run: rpicam-hello --list-cameras")
        print("     → You should see camera 0 AND camera 1")
        print("  3. If only one shows up, re-seat the other cable or try a different cable")
        print("  4. Make sure you enabled cameras in raspi-config → Interface Options")
        sys.exit(1)

    # Configure both cameras identically.
    # BGR888 format gives us frames in BGR order — exactly what OpenCV expects.
    # video_configuration is for continuous streaming (not still photos).
    for cam, name in [(cam_left, "LEFT/cam0"), (cam_right, "RIGHT/cam1")]:
        config = cam.create_video_configuration(
            # Change "BGR888" to "RGB888" if your colors are swapped (e.g. red looks blue)
            main={"size": size, "format": "RGB888"}
        )
        cam.configure(config)
        cam.start()
        print(f"  ✓ {name} initialized at {size[0]}x{size[1]}")

    return cam_left, cam_right


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# THREADED STEREO CAPTURE — Zero-wait frame grabbing
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class StereoCapture:
    """
    Threaded stereo camera capture. Grabs frames in background so the
    main processing loop never waits for the camera.

    Usage:
        cap = StereoCapture()
        frame_l, frame_r = cap.read()
        ...
        cap.stop()
    """

    def __init__(self, size=DEFAULT_SIZE):
        self.cam_left, self.cam_right = init_stereo_cameras(size)
        self.frame_left  = None
        self.frame_right = None
        self.lock = threading.Lock()
        self.running = True

        # Grab initial frames
        self.frame_left  = self.cam_left.capture_array("main")
        self.frame_right = self.cam_right.capture_array("main")

        # Start background thread
        self.thread = threading.Thread(target=self._grab_loop, daemon=True)
        self.thread.start()
        time.sleep(0.5)

    def _grab_loop(self):
        """Continuously grab frames in the background."""
        while self.running:
            fl = self.cam_left.capture_array("main")
            fr = self.cam_right.capture_array("main")
            with self.lock:
                self.frame_left  = fl
                self.frame_right = fr

    def read(self):
        """Get the latest frame pair. Never blocks."""
        with self.lock:
            return self.frame_left.copy(), self.frame_right.copy()

    def stop(self):
        """Stop capture and release cameras."""
        self.running = False
        self.thread.join(timeout=2)
        self.cam_left.stop()
        self.cam_right.stop()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# DEPTH PROCESSOR — Optimized stereo matching pipeline
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class DepthProcessor:
    """
    Optimized stereo depth processor.

    Features:
    - Pre-loaded rectification maps
    - Optional half-resolution processing (4× faster matching)
    - WLS post-filter for clean edges (if opencv-contrib available)
    - Fallback to bilateral filter otherwise
    - StereoBM fast mode option
    """

    def __init__(self, calib_data, params, use_wls=True, half_res=False, use_bm=False):
        # Rectification maps (pre-computed lookup tables)
        self.map_lx = calib_data["map_left_x"]
        self.map_ly = calib_data["map_left_y"]
        self.map_rx = calib_data["map_right_x"]
        self.map_ry = calib_data["map_right_y"]
        self.Q      = calib_data["Q"]
        self.half_res = half_res
        self.use_wls  = use_wls and HAS_WLS
        self.use_bm   = use_bm

        # If half-res, pre-compute downscaled remap tables
        if half_res:
            h, w = self.map_lx.shape[:2]
            self.proc_size = (w // 2, h // 2)
        else:
            self.proc_size = None

        # Focal length and baseline for depth calculation
        focal = self.Q[2, 3]
        baseline_inv = self.Q[3, 2]
        if abs(baseline_inv) > 1e-6:
            self.baseline = abs(1.0 / baseline_inv)
        else:
            self.baseline = float(calib_data["baseline_mm"]) / 1000.0
        self.focal = focal

        # Create stereo matcher
        self.params = params
        self._build_matcher(params)

    def _build_matcher(self, params):
        """Create or update the stereo matcher."""
        num_disp  = params["numDisparities"]
        block     = params["blockSize"]

        if self.use_bm:
            # StereoBM — 3-5× faster than SGBM, good enough with WLS
            self.matcher_left = cv2.StereoBM_create(
                numDisparities = num_disp,
                blockSize      = block,
            )
            self.matcher_left.setMinDisparity(params.get("minDisparity", 0))
            self.matcher_left.setPreFilterCap(params.get("preFilterCap", 31))
            self.matcher_left.setUniquenessRatio(params.get("uniquenessRatio", 10))
            self.matcher_left.setSpeckleWindowSize(params.get("speckleWindowSize", 100))
            self.matcher_left.setSpeckleRange(params.get("speckleRange", 32))
            self.matcher_left.setDisp12MaxDiff(params.get("disp12MaxDiff", 1))
            self.matcher_left.setTextureThreshold(params.get("textureThreshold", 10))
        else:
            # StereoSGBM — higher quality
            self.matcher_left = cv2.StereoSGBM_create(
                minDisparity      = params.get("minDisparity", 0),
                numDisparities    = num_disp,
                blockSize         = block,
                P1                = params.get("P1", 8  * 3 * block**2),
                P2                = params.get("P2", 32 * 3 * block**2),
                disp12MaxDiff     = params.get("disp12MaxDiff", 1),
                uniquenessRatio   = params.get("uniquenessRatio", 10),
                speckleWindowSize = params.get("speckleWindowSize", 100),
                speckleRange      = params.get("speckleRange", 32),
                preFilterCap      = params.get("preFilterCap", 31),
                mode              = params.get("mode", cv2.STEREO_SGBM_MODE_SGBM_3WAY),
            )

        # WLS filter needs a right matcher
        if self.use_wls:
            self.matcher_right = cv2.ximgproc.createRightMatcher(self.matcher_left)
            self.wls = cv2.ximgproc.createDisparityWLSFilter(self.matcher_left)
            self.wls.setLambda(params.get("wls_lambda", 8000))
            self.wls.setSigmaColor(params.get("wls_sigma", 1.5))

    def update_params(self, params):
        """Rebuild matchers with new parameters."""
        self.params = params
        self._build_matcher(params)

    def process(self, frame_l, frame_r):
        """
        Full pipeline: rectify → grayscale → match → filter → colorize.

        Returns: (disp_color, depth_map, rect_l)
            disp_color — colorized disparity for display (BGR)
            depth_map  — depth in meters (float32)
            rect_l     — rectified left frame (for overlay)
        """
        # 1. Rectify
        rect_l = cv2.remap(frame_l, self.map_lx, self.map_ly, cv2.INTER_LINEAR)
        rect_r = cv2.remap(frame_r, self.map_rx, self.map_ry, cv2.INTER_LINEAR)

        # 2. Convert to grayscale
        gray_l = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)

        # 3. Optional downscale for faster matching
        if self.half_res:
            gray_l_proc = cv2.resize(gray_l, self.proc_size, interpolation=cv2.INTER_AREA)
            gray_r_proc = cv2.resize(gray_r, self.proc_size, interpolation=cv2.INTER_AREA)
        else:
            gray_l_proc = gray_l
            gray_r_proc = gray_r

        # 4. Compute disparity
        disp_left = self.matcher_left.compute(gray_l_proc, gray_r_proc)

        # 5. WLS filter or bilateral fallback
        if self.use_wls:
            disp_right = self.matcher_right.compute(gray_r_proc, gray_l_proc)
            disp_filtered = self.wls.filter(disp_left, gray_l_proc,
                                            disparity_map_right=disp_right)
            disparity = disp_filtered.astype(np.float32) / 16.0
        else:
            disparity = disp_left.astype(np.float32) / 16.0

        # 6. Upscale if we processed at half-res
        if self.half_res:
            disparity = cv2.resize(disparity, (gray_l.shape[1], gray_l.shape[0]),
                                   interpolation=cv2.INTER_LINEAR)
            disparity *= 2  # Scale disparity values back up

        # 7. Post-processing (bilateral if no WLS, always median)
        # Use absolute scaling so colors don't jump when objects leave the frame
        max_disp = self.params.get("numDisparities", 64)
        disp_vis = np.clip((disparity / max_disp) * 255.0, 0, 255)
        disp_u8 = np.uint8(disp_vis)

        if not self.use_wls:
            med = self.params.get("bi_median", 5)
            if med > 1:
                med = med if med % 2 == 1 else med + 1
                disp_u8 = cv2.medianBlur(disp_u8, med)
            
            d = self.params.get("bi_d", 7)
            sigma = self.params.get("bi_sigma", 75)
            if d > 0:
                disp_u8 = cv2.bilateralFilter(disp_u8, d, sigma, sigma)

        disp_color = cv2.applyColorMap(disp_u8, cv2.COLORMAP_JET)

        # 8. Depth map (meters)
        depth_map = np.where(
            disparity > 0,
            (self.focal * self.baseline) / (disparity + 1e-6),
            0
        ).astype(np.float32)

        return disp_color, depth_map, rect_l


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CALIBRATION I/O
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def load_stereo_calibration():
    """
    Load stereo calibration data from disk.
    Exits with a clear message if the file doesn't exist.
    """
    if not os.path.exists(STEREO_FILE):
        print("=" * 60)
        print(f"ERROR: Calibration not found: {STEREO_FILE}")
        print("=" * 60)
        print()
        print("You need to complete the calibration steps first:")
        print("  1. python 01_capture_calibration.py   ← capture images")
        print("  2. python 02_calibrate_single.py      ← individual calibration")
        print("  3. python 03_calibrate_stereo.py      ← stereo calibration")
        sys.exit(1)

    data = np.load(STEREO_FILE)
    print(f"  ✓ Loaded calibration from {STEREO_FILE}")
    return data


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SGBM PARAMETERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def get_sgbm_defaults():
    """Sensible SGBM defaults for 640x480 at ~80mm baseline."""
    block = 9
    return {
        "minDisparity":      0,
        "numDisparities":    64,
        "blockSize":         block,
        "preFilterCap":      31,
        "P1_mult":           8,
        "P2_mult":           32,
        "P1":                8  * 3 * block**2,
        "P2":                32 * 3 * block**2,
        "disp12MaxDiff":     1,
        "uniquenessRatio":   10,
        "speckleWindowSize": 100,
        "speckleRange":      32,
        "mode":              cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        "textureThreshold":  10,
        "wls_lambda":        8000,
        "wls_sigma":         1.5,
        "bi_median":         5,
        "bi_d":              7,
        "bi_sigma":          75,
    }


def load_sgbm_params():
    """Load SGBM params from saved JSON, or return defaults."""
    if os.path.exists(SGBM_FILE):
        with open(SGBM_FILE, "r") as f:
            params = json.load(f)
        print(f"  ✓ Loaded SGBM params from {SGBM_FILE}")
        return params
    print("  ℹ Using default SGBM params (tune with 05_tune_depth.py)")
    return get_sgbm_defaults()


def save_sgbm_params(params):
    """Save SGBM params to JSON."""
    with open(SGBM_FILE, "w") as f:
        json.dump(params, f, indent=2)
    print(f"  ✓ Saved SGBM params to {SGBM_FILE}")


def create_sgbm(params):
    """Create a StereoSGBM matcher from a params dict."""
    return cv2.StereoSGBM_create(
        minDisparity      = params.get("minDisparity", 0),
        numDisparities    = params["numDisparities"],
        blockSize         = params["blockSize"],
        P1                = params["P1"],
        P2                = params["P2"],
        disp12MaxDiff     = params.get("disp12MaxDiff", 1),
        uniquenessRatio   = params.get("uniquenessRatio", 10),
        speckleWindowSize = params.get("speckleWindowSize", 100),
        speckleRange      = params.get("speckleRange", 32),
        preFilterCap      = params.get("preFilterCap", 31),
        mode              = cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
