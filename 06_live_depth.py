#!/usr/bin/env python3
"""
06_live_depth.py — Real-time depth estimation (performance-optimized).

PERFORMANCE FEATURES:
    - Threaded camera capture (processing never waits for camera)
    - WLS post-filter (cleaner edges than bilateral, from opencv-contrib)
    - Optional half-resolution processing (press 'h' — 4× faster matching)
    - Optional StereoBM fast mode (press 'b' — 3-5× faster than SGBM)
    - Click to measure depth

CONTROLS:
    Click  — Measure depth at point
    f      — Toggle WLS/bilateral filter
    h      — Toggle half-resolution processing
    b      — Toggle StereoBM (fast) vs StereoSGBM (quality)
    q      — Quit

USAGE:    python 06_live_depth.py
REQUIRES: calibration_data/stereo_params.npz
"""

import cv2
import numpy as np
import time
from stereo_utils import (
    StereoCapture, DepthProcessor,
    load_stereo_calibration, load_depth_params, HAS_WLS,
)


click_point = None
depth_map_ref = None


def on_mouse(event, x, y, flags, param):
    global click_point
    if event == cv2.EVENT_LBUTTONDOWN:
        click_point = (x, y)


def main():
    global click_point, depth_map_ref

    print("=" * 60)
    print("  STEP 6: Live Depth Map (Optimized)")
    print("=" * 60)
    print()

    # Load calibration
    calib = load_stereo_calibration()
    params = load_depth_params()

    # State
    use_wls  = HAS_WLS
    half_res = False
    use_bm   = False

    print(f"  WLS filter:  {'available' if HAS_WLS else 'not available (install opencv-contrib-python)'}")
    print()
    print("  Controls:")
    print("    Click = measure depth")
    print("    f = toggle filter  h = half-res  b = BM/SGBM  q = quit")
    print()

    # Initialize threaded capture
    cap = StereoCapture()

    # Initialize depth processor
    proc = DepthProcessor(calib, params, use_wls=use_wls,
                          half_res=half_res, use_bm=use_bm)

    print(f"  Focal: {proc.focal:.1f} px  Baseline: {proc.baseline*1000:.1f} mm")

    # Window
    win = "Live Depth"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    fps_time = time.time()
    frame_count = 0
    fps = 0.0
    last_depth_text = ""

    while True:
        # 1. Grab latest frames (non-blocking, from background thread)
        frame_l, frame_r = cap.read()

        # 2. Process: rectify → match → filter → colorize
        disp_color, depth_map, rect_l = proc.process(frame_l, frame_r)
        depth_map_ref = depth_map

        # 3. Handle click measurement
        h, w = rect_l.shape[:2]
        if click_point is not None:
            cx, cy = click_point
            dx = cx - w  # depth map is on right half of display
            if 0 <= dx < w and 0 <= cy < h:
                d = depth_map[cy, dx]
                if 0 < d < 50:
                    last_depth_text = f"{d:.2f}m ({d*100:.0f}cm)"
                    cv2.circle(disp_color, (dx, cy), 6, (255, 255, 255), 2)
                else:
                    last_depth_text = "N/A"
                print(f"  Depth at ({dx},{cy}): {last_depth_text}")
            click_point = None

        # 4. FPS
        frame_count += 1
        if time.time() - fps_time >= 1.0:
            fps = frame_count / (time.time() - fps_time)
            frame_count = 0
            fps_time = time.time()

        # 5. Overlays
        mode = "BM" if use_bm else "SGBM"
        filt = "WLS" if proc.use_wls else "bilateral"
        res  = "320x240" if half_res else "640x480"
        info = f"FPS:{fps:.0f} {mode} {filt} {res}"

        cv2.putText(rect_l, info, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        if last_depth_text:
            cv2.putText(disp_color, f"Depth: {last_depth_text}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # 6. Display: Left | Depth
        display = cv2.hconcat([rect_l, disp_color])
        cv2.imshow(win, display)

        # 7. Key handling
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('f'):
            use_wls = not use_wls if HAS_WLS else False
            proc = DepthProcessor(calib, params, use_wls=use_wls,
                                  half_res=half_res, use_bm=use_bm)
            print(f"  Filter: {'WLS' if use_wls else 'bilateral'}")
        elif key == ord('h'):
            half_res = not half_res
            proc = DepthProcessor(calib, params, use_wls=use_wls,
                                  half_res=half_res, use_bm=use_bm)
            print(f"  Resolution: {'half (320x240)' if half_res else 'full (640x480)'}")
        elif key == ord('b'):
            use_bm = not use_bm
            proc = DepthProcessor(calib, params, use_wls=use_wls,
                                  half_res=half_res, use_bm=use_bm)
            print(f"  Matcher: {'StereoBM (fast)' if use_bm else 'StereoSGBM (quality)'}")

    cap.stop()
    cv2.destroyAllWindows()
    print("\n  Done!")


if __name__ == "__main__":
    main()
