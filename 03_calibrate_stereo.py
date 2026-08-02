#!/usr/bin/env python3
"""
03_calibrate_stereo.py — Stereo calibration: find the relationship between cameras.

PURPOSE:
    Using the individual calibrations from Step 02, compute:
      - R, T: Rotation and Translation between the two cameras
      - E, F: Essential and Fundamental matrices
      - Rectification maps: pre-computed warps to align both images

    After this step, you have everything needed for depth estimation.

WHAT YOU LEARN:
    - What stereo extrinsics (R, T) mean physically
    - What rectification does and why it's essential
    - The Q matrix that converts disparity → 3D coordinates

USAGE:    python 03_calibrate_stereo.py
REQUIRES: calibration_data/cam_left.npz, calibration_data/cam_right.npz
PRODUCES: calibration_data/stereo_params.npz
"""

import cv2
import numpy as np
import os
import sys
import glob
from stereo_utils import (
    CHECKERBOARD, SQUARE_SIZE, IMAGE_DIR, CALIB_DIR, STEREO_FILE
)


def main():
    print("=" * 60)
    print("  STEP 3: Stereo Calibration")
    print("=" * 60)
    print()

    # ── Check prerequisites ──────────────────────────────────────────
    left_calib  = os.path.join(CALIB_DIR, "cam_left.npz")
    right_calib = os.path.join(CALIB_DIR, "cam_right.npz")

    if not os.path.exists(left_calib) or not os.path.exists(right_calib):
        print("  ERROR: Individual calibrations not found.")
        print(f"  Expected: {left_calib} and {right_calib}")
        print("  Run Step 02 first: python 02_calibrate_single.py")
        sys.exit(1)

    if not os.path.isdir(IMAGE_DIR):
        print(f"  ERROR: Image directory '{IMAGE_DIR}/' not found.")
        print("  Run Step 01 first: python 01_capture_calibration.py")
        sys.exit(1)

    # Load individual calibrations
    cal_l = np.load(left_calib)
    cal_r = np.load(right_calib)
    K_l, dist_l = cal_l["K"], cal_l["dist"]
    K_r, dist_r = cal_r["K"], cal_r["dist"]
    image_size  = tuple(cal_l["image_size"])

    print(f"  Loaded LEFT  calibration (RMS={float(cal_l['rms']):.4f})")
    print(f"  Loaded RIGHT calibration (RMS={float(cal_r['rms']):.4f})")

    # ── Find matching corner pairs ───────────────────────────────────
    # For stereo calibration, we need corners detected in BOTH images
    # of each pair simultaneously.

    left_imgs  = sorted(glob.glob(os.path.join(IMAGE_DIR, "left_*.png")))
    right_imgs = sorted(glob.glob(os.path.join(IMAGE_DIR, "right_*.png")))
    num_pairs  = min(len(left_imgs), len(right_imgs))

    print(f"  Processing {num_pairs} image pairs...")

    # 3D object points
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE

    obj_points = []
    img_points_l = []
    img_points_r = []
    used_pairs = 0

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for i in range(num_pairs):
        img_l = cv2.imread(left_imgs[i])
        img_r = cv2.imread(right_imgs[i])
        if img_l is None or img_r is None:
            continue

        gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        found_l, corners_l = cv2.findChessboardCorners(gray_l, CHECKERBOARD, flags)
        found_r, corners_r = cv2.findChessboardCorners(gray_r, CHECKERBOARD, flags)

        if found_l and found_r:
            corners_l = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), criteria)
            corners_r = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points_l.append(corners_l)
            img_points_r.append(corners_r)
            used_pairs += 1
        else:
            side = "LEFT" if not found_l else "RIGHT"
            print(f"    Pair {i:2d}: corners not found in {side}, skipping")

    print(f"  Usable pairs: {used_pairs}/{num_pairs}")

    if used_pairs < 10:
        print("  ERROR: Need at least 10 usable pairs for stereo calibration.")
        print("  Capture more images with Step 01.")
        sys.exit(1)

    # ── Stereo calibration ───────────────────────────────────────────
    print()
    print("  Running cv2.stereoCalibrate...")
    print("  (This fixes the intrinsics from Step 02 and only solves for R, T)")

    stereo_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)

    rms, K_l, dist_l, K_r, dist_r, R, T, E, F = cv2.stereoCalibrate(
        obj_points, img_points_l, img_points_r,
        K_l, dist_l, K_r, dist_r,
        image_size,
        flags=cv2.CALIB_FIX_INTRINSIC,   # Don't re-optimize intrinsics
        criteria=stereo_criteria,
    )

    # ── Quality report ───────────────────────────────────────────────
    baseline = np.linalg.norm(T) * 1000  # Convert to mm

    print(f"\n  Stereo calibration results:")
    print(f"    RMS error: {rms:.4f}")
    print(f"    Baseline:  {baseline:.1f} mm")

    if rms < 0.5:
        print(f"    Quality:   ★★★ EXCELLENT")
    elif rms < 1.0:
        print(f"    Quality:   ★★  GOOD")
    else:
        print(f"    Quality:   ★   POOR")
        print(f"    TIP: Re-mount cameras more rigidly and recalibrate.")

    # ── Rectification ────────────────────────────────────────────────
    # stereoRectify computes the rotation matrices (R1, R2) and projection
    # matrices (P1, P2) needed to align both camera views so that
    # corresponding points lie on the same horizontal line.
    print()
    print("  Computing rectification maps...")

    R1, R2, P1, P2, Q, roi_l, roi_r = cv2.stereoRectify(
        K_l, dist_l, K_r, dist_r,
        image_size, R, T,
        alpha=0,   # 0 = crop to valid pixels, 1 = keep all pixels
    )

    # Pre-compute the rectification lookup tables.
    # These are applied to every frame with cv2.remap() — very fast.
    map_lx, map_ly = cv2.initUndistortRectifyMap(
        K_l, dist_l, R1, P1, image_size, cv2.CV_16SC2
    )
    map_rx, map_ry = cv2.initUndistortRectifyMap(
        K_r, dist_r, R2, P2, image_size, cv2.CV_16SC2
    )

    # ── Save everything ──────────────────────────────────────────────
    np.savez(
        STEREO_FILE,
        # Intrinsics
        K_left=K_l, dist_left=dist_l,
        K_right=K_r, dist_right=dist_r,
        # Extrinsics
        R=R, T=T, E=E, F=F,
        # Rectification
        R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
        # Pre-computed remap tables (for fast runtime rectification)
        map_left_x=map_lx, map_left_y=map_ly,
        map_right_x=map_rx, map_right_y=map_ry,
        # Metadata
        image_size=np.array(image_size),
        stereo_rms=np.array(rms),
        baseline_mm=np.array(baseline),
    )

    print(f"\n  ✓ Saved stereo calibration → {STEREO_FILE}")
    print()
    print("  Next: python 04_verify_rectification.py")


if __name__ == "__main__":
    main()
