#!/usr/bin/env python3
"""
01_capture_calibration.py — Capture checkerboard image pairs.

PURPOSE:
    Stream both cameras live and save synchronized image pairs of your
    checkerboard pattern. You need 20-30 good pairs taken from different
    angles and distances. The checkerboard corners are detected in real-time
    so you can see if the board is being recognized before saving.

USAGE:  python 01_capture_calibration.py

CONTROLS:
    SPACE = Save current pair (only when BOTH cameras detect the board)
    q     = Quit

OUTPUT: images/left_XX.png and images/right_XX.png

TIPS:
    - Hold the board at different angles (tilted, rotated)
    - Vary the distance (close, medium, far)
    - Cover all regions of the frame, especially corners
    - Keep the board FLAT — no bending!
    - Aim for 20-30 pairs minimum
"""

import cv2
import os
import time
from stereo_utils import init_stereo_cameras, CHECKERBOARD, IMAGE_DIR


def main():
    print("=" * 60)
    print("  STEP 1: Capture Calibration Images")
    print("=" * 60)
    print()
    print(f"  Checkerboard: {CHECKERBOARD[0]}x{CHECKERBOARD[1]} inner corners")
    print(f"  Output dir:   {IMAGE_DIR}/")
    print()
    print("  SPACE = Save pair (both cameras must see the board)")
    print("  q     = Quit")
    print()

    os.makedirs(IMAGE_DIR, exist_ok=True)

    cam_left, cam_right = init_stereo_cameras()
    time.sleep(1)

    # Count existing pairs so we can continue a previous session
    existing = sorted([f for f in os.listdir(IMAGE_DIR) if f.startswith("left_")])
    pair_count = len(existing)
    if pair_count > 0:
        print(f"  ℹ Found {pair_count} existing pairs. Continuing from there.")

    while True:
        frame_left  = cam_left.capture_array("main")
        frame_right = cam_right.capture_array("main")

        # Detect checkerboard corners in both frames
        gray_l = cv2.cvtColor(frame_left,  cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(frame_right, cv2.COLOR_BGR2GRAY)

        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK
        found_l, corners_l = cv2.findChessboardCorners(gray_l, CHECKERBOARD, flags)
        found_r, corners_r = cv2.findChessboardCorners(gray_r, CHECKERBOARD, flags)

        # Draw detection feedback on display copies
        disp_l = frame_left.copy()
        disp_r = frame_right.copy()

        if found_l:
            cv2.drawChessboardCorners(disp_l, CHECKERBOARD, corners_l, True)
        if found_r:
            cv2.drawChessboardCorners(disp_r, CHECKERBOARD, corners_r, True)

        # Status overlays
        both_found = found_l and found_r
        color_l = (0, 255, 0) if found_l else (0, 0, 255)
        color_r = (0, 255, 0) if found_r else (0, 0, 255)

        cv2.putText(disp_l, f"Pairs: {pair_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(disp_l, "LEFT: FOUND" if found_l else "LEFT: ---",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_l, 2)
        cv2.putText(disp_r, "RIGHT: FOUND" if found_r else "RIGHT: ---",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_r, 2)

        # Bottom status bar
        combined = cv2.hconcat([disp_l, disp_r])
        status = ">> SPACE to save <<" if both_found else "Move board until both cameras detect it"
        s_color = (0, 255, 0) if both_found else (0, 0, 255)
        cv2.putText(combined, status, (10, combined.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, s_color, 2)

        cv2.imshow("Capture Calibration  |  SPACE=save  q=quit", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' ') and both_found:
            left_path  = os.path.join(IMAGE_DIR, f"left_{pair_count:02d}.png")
            right_path = os.path.join(IMAGE_DIR, f"right_{pair_count:02d}.png")
            cv2.imwrite(left_path,  frame_left)
            cv2.imwrite(right_path, frame_right)
            pair_count += 1
            print(f"  ✓ Saved pair #{pair_count}:  {left_path}  {right_path}")

    cam_left.stop()
    cam_right.stop()
    cv2.destroyAllWindows()

    print()
    print(f"  Total pairs saved: {pair_count}")
    if pair_count < 15:
        print("  ⚠ You have < 15 pairs. Consider capturing more for better results.")
    elif pair_count >= 20:
        print("  ✓ 20+ pairs — great! Proceed to Step 02.")
    print()
    print("  Next: python 02_calibrate_single.py")


if __name__ == "__main__":
    main()
