#!/usr/bin/env python3
"""
04_verify_rectification.py — Visual proof that your calibration works.

PURPOSE:
    This is the "did it actually work?" sanity check. It takes a frame pair,
    applies rectification, and draws horizontal lines across both images.
    If calibration is good, the SAME object should sit on the SAME
    horizontal line in both the left and right rectified images.

WHAT YOU LEARN:
    - What rectification looks like visually
    - How to tell if your calibration is good enough for depth

USAGE:    python 04_verify_rectification.py
REQUIRES: calibration_data/stereo_params.npz from Step 03
"""

import cv2
import numpy as np
import os
import sys
import glob
from stereo_utils import load_stereo_calibration, IMAGE_DIR


def draw_epipolar_lines(img_left, img_right, num_lines=20):
    """
    Draw horizontal colored lines across both images.
    If rectification is correct, the same object appears at the same
    vertical position (same line) in both images.
    """
    h = img_left.shape[0]
    combined = cv2.hconcat([img_left, img_right])

    for i in range(num_lines):
        y = int(h * (i + 1) / (num_lines + 1))
        color = tuple(int(c) for c in np.random.randint(0, 255, 3).tolist())
        cv2.line(combined, (0, y), (combined.shape[1], y), color, 1)

    return combined


def main():
    print("=" * 60)
    print("  STEP 4: Verify Rectification")
    print("=" * 60)
    print()

    # Load calibration
    calib = load_stereo_calibration()
    map_lx = calib["map_left_x"]
    map_ly = calib["map_left_y"]
    map_rx = calib["map_right_x"]
    map_ry = calib["map_right_y"]

    # Try to use live cameras first, fall back to saved images
    use_live = False
    cam_left = cam_right = None

    try:
        from stereo_utils import init_stereo_cameras
        cam_left, cam_right = init_stereo_cameras()
        use_live = True
        print("  Using live camera feeds.")
        print("  Press 'q' to quit.")
    except SystemExit:
        print("  No cameras available. Using saved images from images/ ...")

    if not use_live:
        # Load a saved image pair
        left_imgs  = sorted(glob.glob(os.path.join(IMAGE_DIR, "left_*.png")))
        right_imgs = sorted(glob.glob(os.path.join(IMAGE_DIR, "right_*.png")))

        if not left_imgs or not right_imgs:
            print(f"  ERROR: No images found in {IMAGE_DIR}/")
            print("  Either connect cameras or provide saved images.")
            sys.exit(1)

        # Use the first pair
        img_l = cv2.imread(left_imgs[0])
        img_r = cv2.imread(right_imgs[0])
        print(f"  Loaded: {left_imgs[0]}, {right_imgs[0]}")

    print()
    print("  HOW TO READ THIS:")
    print("    Top:    ORIGINAL images (before rectification)")
    print("    Bottom: RECTIFIED images with horizontal lines")
    print("    → If the same object sits on the same colored line")
    print("      in both left and right, your calibration is GOOD.")
    print()

    while True:
        if use_live:
            img_l = cam_left.capture_array("main")
            img_r = cam_right.capture_array("main")

        # Apply rectification
        rect_l = cv2.remap(img_l, map_lx, map_ly, cv2.INTER_LINEAR)
        rect_r = cv2.remap(img_r, map_rx, map_ry, cv2.INTER_LINEAR)

        # Original side-by-side (no lines)
        original = cv2.hconcat([img_l, img_r])
        cv2.putText(original, "ORIGINAL (before rectification)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Rectified side-by-side with epipolar lines
        rectified = draw_epipolar_lines(rect_l.copy(), rect_r.copy())
        cv2.putText(rectified, "RECTIFIED (lines should align objects)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Stack vertically: original on top, rectified on bottom
        display = cv2.vconcat([original, rectified])

        # Scale down if too large for screen
        max_width = 1280
        if display.shape[1] > max_width:
            scale = max_width / display.shape[1]
            display = cv2.resize(display, None, fx=scale, fy=scale)

        cv2.imshow("Rectification Check  |  Press 'q' to quit", display)

        key = cv2.waitKey(1 if use_live else 0) & 0xFF
        if key == ord('q'):
            break
        if not use_live:
            break

    if use_live:
        cam_left.stop()
        cam_right.stop()
    cv2.destroyAllWindows()

    print("  If the lines align objects across both images, proceed to Step 05!")
    print()
    print("  Next: python 05_tune_depth.py")


if __name__ == "__main__":
    main()
