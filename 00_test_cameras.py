#!/usr/bin/env python3
"""
00_test_cameras.py — Verify both CSI cameras are working.

PURPOSE:
    This is your FIRST sanity check. Run this before anything else.
    It opens both cameras and shows their feeds side-by-side.
    If you see two live feeds, your hardware is good.

USAGE:  python 00_test_cameras.py
QUIT:   Press 'q'
"""

import cv2
import time
from stereo_utils import init_stereo_cameras


def main():
    print("=" * 60)
    print("  STEP 0: Camera Test")
    print("=" * 60)
    print()
    print("Opening both cameras...")
    print("You should see two live feeds side-by-side.")
    print("Press 'q' to quit.")
    print()

    cam_left, cam_right = init_stereo_cameras()

    # Let auto-exposure stabilize
    time.sleep(1)

    # FPS tracking
    fps_time = time.time()
    frame_count = 0
    fps = 0.0

    while True:
        frame_left  = cam_left.capture_array("main")
        frame_right = cam_right.capture_array("main")

        # Update FPS counter every second
        frame_count += 1
        elapsed = time.time() - fps_time
        if elapsed >= 1.0:
            fps = frame_count / elapsed
            frame_count = 0
            fps_time = time.time()

        # Label each feed so you know which is which
        cv2.putText(frame_left,  "LEFT (cam 0)",  (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame_right, "RIGHT (cam 1)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame_left,  f"FPS: {fps:.1f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Show side-by-side
        combined = cv2.hconcat([frame_left, frame_right])
        cv2.imshow("Stereo Camera Test  |  Press 'q' to quit", combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam_left.stop()
    cam_right.stop()
    cv2.destroyAllWindows()

    print()
    print("Both cameras working! Proceed to Step 01.")


if __name__ == "__main__":
    main()
