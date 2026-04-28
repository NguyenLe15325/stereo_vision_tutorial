#!/usr/bin/env python3
"""
02_calibrate_single.py — Calibrate each camera individually.

PURPOSE:
    Find the intrinsic parameters for each camera:
      - K matrix (focal length + principal point)
      - Distortion coefficients (lens warp)

    This script AUTOMATICALLY removes bad images and re-calibrates
    iteratively until the RMS error stabilizes.

USAGE:    python 02_calibrate_single.py
REQUIRES: Checkerboard images from Step 01 in images/
PRODUCES: calibration_data/cam_left.npz, calibration_data/cam_right.npz
"""

import cv2
import numpy as np
import os
import sys
import glob
from stereo_utils import CHECKERBOARD, SQUARE_SIZE, IMAGE_DIR, CALIB_DIR


def find_corners(image_paths, label):
    """
    Find checkerboard corners in a list of images.

    Returns:
        obj_points  — 3D points in real-world space
        img_points  — 2D points detected in each image
        image_size  — (width, height) of the images
        good, bad   — lists of filenames that succeeded/failed
    """
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE

    obj_points = []
    img_points = []
    image_size = None
    good = []
    bad  = []

    for path in sorted(image_paths):
        img = cv2.imread(path)
        if img is None:
            print(f"    ⚠ Cannot read {path}, skipping")
            bad.append(os.path.basename(path))
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])

        found, corners = cv2.findChessboardCorners(
            gray, CHECKERBOARD,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        if found:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(corners)
            good.append(os.path.basename(path))
        else:
            bad.append(os.path.basename(path))

    return obj_points, img_points, image_size, good, bad


def calibrate_with_auto_filter(obj_points, img_points, image_size, label,
                                max_rounds=5, error_threshold=0.7):
    """
    Calibrate a camera, then iteratively remove the worst images
    until RMS stabilizes or all images are within threshold.

    This is the "bulletproof" version — it automatically cleans up
    bad captures instead of asking you to manually delete files.

    Returns: (rms, K, dist, kept_indices)
    """
    indices = list(range(len(obj_points)))

    for round_num in range(max_rounds):
        # Calibrate with current set of images
        cur_obj = [obj_points[i] for i in indices]
        cur_img = [img_points[i] for i in indices]

        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
            cur_obj, cur_img, image_size, None, None
        )

        # Compute per-image errors
        errors = []
        for i in range(len(cur_obj)):
            projected, _ = cv2.projectPoints(
                cur_obj[i], rvecs[i], tvecs[i], K, dist
            )
            err = cv2.norm(cur_img[i], projected, cv2.NORM_L2) / len(projected)
            errors.append(err)

        # Print round results
        if round_num == 0:
            print(f"\n    Initial calibration ({len(indices)} images):")
        else:
            print(f"\n    Round {round_num} ({len(indices)} images):")

        for i, err in enumerate(errors):
            flag = " ← REMOVING" if err > error_threshold else ""
            print(f"      Image {indices[i]:2d}: {err:.4f}{flag}")

        print(f"      RMS: {rms:.4f}")

        # Find images above threshold
        bad_in_round = [i for i, err in enumerate(errors) if err > error_threshold]

        if not bad_in_round:
            print(f"    ✓ All images within threshold ({error_threshold})")
            break

        # Don't remove too many — keep at least 8 images
        if len(indices) - len(bad_in_round) < 8:
            # Only remove the single worst image
            worst = max(range(len(errors)), key=lambda i: errors[i])
            bad_in_round = [worst]
            print(f"    (keeping minimum 8 images, removing only worst)")

        # Remove bad images
        new_indices = [indices[i] for i in range(len(indices)) if i not in bad_in_round]
        removed = len(indices) - len(new_indices)
        indices = new_indices
        print(f"    Removed {removed} bad image(s), {len(indices)} remaining")

        if len(indices) < 8:
            print("    ⚠ Only 8 images left, stopping filter")
            break

    # Final calibration with clean set
    cur_obj = [obj_points[i] for i in indices]
    cur_img = [img_points[i] for i in indices]
    rms, K, dist, _, _ = cv2.calibrateCamera(
        cur_obj, cur_img, image_size, None, None
    )

    # Summary
    print(f"\n    {label} FINAL results:")
    print(f"      Images used:     {len(indices)}/{len(obj_points)}")
    print(f"      RMS error:       {rms:.4f}")
    print(f"      Focal length:    fx={K[0,0]:.1f}  fy={K[1,1]:.1f} px")
    print(f"      Principal point: cx={K[0,2]:.1f}  cy={K[1,2]:.1f} px")

    if rms < 0.5:
        print(f"      Quality: ★★★ EXCELLENT")
    elif rms < 1.0:
        print(f"      Quality: ★★  GOOD")
    else:
        print(f"      Quality: ★   POOR")
        print(f"      This likely means the checkerboard is too small on screen,")
        print(f"      or the cameras moved during capture (check your mounting).")

    return rms, K, dist, indices


def main():
    print("=" * 60)
    print("  STEP 2: Individual Camera Calibration")
    print("  (with automatic bad-image filtering)")
    print("=" * 60)
    print()

    # ── Check prerequisites ──────────────────────────────────────────
    if not os.path.isdir(IMAGE_DIR):
        print(f"  ERROR: Directory '{IMAGE_DIR}/' not found.")
        print(f"  Run Step 01 first: python 01_capture_calibration.py")
        sys.exit(1)

    left_imgs  = sorted(glob.glob(os.path.join(IMAGE_DIR, "left_*.png")))
    right_imgs = sorted(glob.glob(os.path.join(IMAGE_DIR, "right_*.png")))

    if not left_imgs or not right_imgs:
        print(f"  ERROR: No calibration images in {IMAGE_DIR}/")
        print(f"  Run Step 01 first: python 01_capture_calibration.py")
        sys.exit(1)

    num_pairs = min(len(left_imgs), len(right_imgs))
    print(f"  Found {num_pairs} image pairs in {IMAGE_DIR}/")

    if len(left_imgs) != len(right_imgs):
        print(f"  ⚠ Mismatch: {len(left_imgs)} left, {len(right_imgs)} right. Using {num_pairs}.")

    # ── Calibrate LEFT ───────────────────────────────────────────────
    print(f"\n  {'─' * 50}")
    print(f"  LEFT CAMERA")
    print(f"  {'─' * 50}")

    obj_l, img_l, size_l, good_l, bad_l = find_corners(left_imgs[:num_pairs], "LEFT")
    print(f"    Corners found in {len(good_l)}/{num_pairs} images")
    if bad_l:
        print(f"    Failed: {bad_l}")

    if len(good_l) < 8:
        print("  ERROR: Need at least 8 good images. Capture more with Step 01.")
        sys.exit(1)

    rms_l, K_l, dist_l, kept_l = calibrate_with_auto_filter(
        obj_l, img_l, size_l, "LEFT"
    )

    # ── Calibrate RIGHT ──────────────────────────────────────────────
    print(f"\n  {'─' * 50}")
    print(f"  RIGHT CAMERA")
    print(f"  {'─' * 50}")

    obj_r, img_r, size_r, good_r, bad_r = find_corners(right_imgs[:num_pairs], "RIGHT")
    print(f"    Corners found in {len(good_r)}/{num_pairs} images")
    if bad_r:
        print(f"    Failed: {bad_r}")

    if len(good_r) < 8:
        print("  ERROR: Need at least 8 good images. Capture more with Step 01.")
        sys.exit(1)

    rms_r, K_r, dist_r, kept_r = calibrate_with_auto_filter(
        obj_r, img_r, size_r, "RIGHT"
    )

    # ── Save ─────────────────────────────────────────────────────────
    os.makedirs(CALIB_DIR, exist_ok=True)

    left_file = os.path.join(CALIB_DIR, "cam_left.npz")
    np.savez(left_file, K=K_l, dist=dist_l, rms=np.array(rms_l),
             image_size=np.array(size_l))
    print(f"\n  ✓ Saved LEFT calibration  → {left_file}")

    right_file = os.path.join(CALIB_DIR, "cam_right.npz")
    np.savez(right_file, K=K_r, dist=dist_r, rms=np.array(rms_r),
             image_size=np.array(size_r))
    print(f"  ✓ Saved RIGHT calibration → {right_file}")

    print()
    print("  Next: python 03_calibrate_stereo.py")


if __name__ == "__main__":
    main()
