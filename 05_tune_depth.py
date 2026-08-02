#!/usr/bin/env python3
"""
05_tune_depth.py — Interactive SGBM parameter tuner (optimized).

PURPOSE:
    Escape "tuning hell" — adjust SGBM parameters with trackbars and
    see the effect in real-time. Parameter names and current values
    are overlaid directly on the display.

CONTROLS:
    Trackbars  — adjust SGBM parameters
    s          — Save current parameters to depth_params.json
    r          — Reset to defaults
    w          — Toggle WLS filter (cleaner edges)
    b          — Toggle StereoBM (faster) vs StereoSGBM (better)
    q          — Quit

USAGE:    python 05_tune_depth.py
REQUIRES: calibration_data/stereo_params.npz from Step 03
PRODUCES: depth_params.json
"""

import cv2
import numpy as np
import time
from stereo_utils import (
    StereoCapture, DepthProcessor,
    load_stereo_calibration, get_sgbm_defaults,
    save_depth_params, load_depth_params, HAS_WLS,
)


def draw_params_panel(img, params, fps, use_wls, use_bm):
    """Draw current parameter values directly on the image."""
    h, w = img.shape[:2]

    # Semi-transparent background
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (270, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

    y = 22
    mode = "BM" if use_bm else "SGBM"
    filt = "WLS" if use_wls else "bilateral"
    cv2.putText(img, f"FPS:{fps:.0f}  {mode}+{filt}", (6, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

    items = [
        ("numDisp",        params["numDisparities"], "depth range"),
        ("blockSize",      params["blockSize"],      "match window"),
        ("P1 mult",        params.get("P1_mult", 8), "smooth small"),
        ("P2 mult",        params.get("P2_mult", 32),"smooth large"),
        ("uniqueness",     params["uniquenessRatio"], "match conf"),
        ("speckleWin",     params["speckleWindowSize"], "noise filter"),
        ("speckleRange",   params["speckleRange"],   "noise range"),
        ("d12MaxDiff",     params["disp12MaxDiff"],  "L-R check"),
        ("texture(BM)",    params.get("textureThreshold", 10), "BM texture"),
        ("wls_lambda",     params.get("wls_lambda", 8000), "WLS smooth"),
        ("wls_sigma",      params.get("wls_sigma", 1.5), "WLS edge"),
        ("median(bi)",     params.get("bi_median", 5), "bi pre-blur"),
        ("bi_d(bi)",       params.get("bi_d", 7), "bi radius"),
        ("bi_sig(bi)",     params.get("bi_sigma", 75), "bi smooth"),
    ]

    y += 28
    for name, val, desc in items:
        cv2.putText(img, f"{name}: {val}", (6, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        cv2.putText(img, f"({desc})", (170, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (140, 140, 140), 1)
        y += 20

    y += 8
    cv2.putText(img, "s=save r=reset w=wls b=bm q=quit", (6, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 200, 200), 1)

    return img


def main():
    print("=" * 60)
    print("  STEP 5: SGBM Parameter Tuner (Optimized)")
    print("=" * 60)
    print()
    print(f"  WLS filter: {'available' if HAS_WLS else 'not available'}")
    print("  Controls: s=save r=reset w=wls b=bm/sgbm q=quit")
    print()

    # Load calibration
    calib = load_stereo_calibration()
    params = load_depth_params()

    # State
    use_wls = HAS_WLS
    use_bm  = False

    # Threaded capture
    cap = StereoCapture()

    # Depth processor
    proc = DepthProcessor(calib, params, use_wls=use_wls, use_bm=use_bm)

    # ── Trackbar window ──────────────────────────────────────────────
    ctrl = "Controls"
    cv2.namedWindow(ctrl, cv2.WINDOW_AUTOSIZE)

    def noop(_):
        pass

    cv2.createTrackbar("minDisp +50", ctrl, params.get("minDisparity", 0) + 50, 100, noop)
    cv2.createTrackbar("numDisp x16", ctrl, params["numDisparities"] // 16, 16, noop)
    cv2.createTrackbar("blockSize",   ctrl, params["blockSize"], 31, noop)
    cv2.createTrackbar("preFilterCap",ctrl, params.get("preFilterCap", 31), 63, noop)
    cv2.createTrackbar("uniqueness",  ctrl, params.get("uniquenessRatio", 10), 25, noop)
    cv2.createTrackbar("speckleWin",  ctrl, params.get("speckleWindowSize", 100), 200, noop)
    cv2.createTrackbar("speckleRng",  ctrl, params.get("speckleRange", 32), 50, noop)
    cv2.createTrackbar("d12MaxDiff",  ctrl, params.get("disp12MaxDiff", 1) + 1, 11, noop)
    cv2.createTrackbar("P1 mult",     ctrl, params.get("P1_mult", 8), 20, noop)
    cv2.createTrackbar("P2 mult",     ctrl, params.get("P2_mult", 32), 100, noop)
    cv2.createTrackbar("mode(SGBM)",  ctrl, params.get("mode", 2), 3, noop)
    cv2.createTrackbar("texture(BM)", ctrl, params.get("textureThreshold", 10), 100, noop)
    cv2.createTrackbar("wls lambda x1k", ctrl, params.get("wls_lambda", 8000) // 1000, 20, noop)
    cv2.createTrackbar("wls sigma x10",  ctrl, int(params.get("wls_sigma", 1.5) * 10), 50, noop)
    cv2.createTrackbar("bi median", ctrl, params.get("bi_median", 5), 15, noop)
    cv2.createTrackbar("bi radius d", ctrl, params.get("bi_d", 7), 20, noop)
    cv2.createTrackbar("bi sigma", ctrl, params.get("bi_sigma", 75), 150, noop)

    win = "Depth Tuner"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    fps_time = time.time()
    frame_count = 0
    fps = 0.0
    params_changed = False

    while True:
        frame_l, frame_r = cap.read()

        # Read trackbar values
        min_disp  = cv2.getTrackbarPos("minDisp +50", ctrl) - 50
        num_disp  = max(1, cv2.getTrackbarPos("numDisp x16", ctrl)) * 16
        block     = cv2.getTrackbarPos("blockSize", ctrl)
        block     = max(1, block if block % 2 == 1 else block + 1)
        pre_cap   = max(1, cv2.getTrackbarPos("preFilterCap", ctrl))
        uniq      = cv2.getTrackbarPos("uniqueness", ctrl)
        spk_win   = cv2.getTrackbarPos("speckleWin", ctrl)
        spk_range = cv2.getTrackbarPos("speckleRng", ctrl)
        d12       = cv2.getTrackbarPos("d12MaxDiff", ctrl) - 1
        
        p1_m      = cv2.getTrackbarPos("P1 mult", ctrl)
        p2_m      = max(p1_m + 1, cv2.getTrackbarPos("P2 mult", ctrl)) # P2 must be > P1
        mode      = cv2.getTrackbarPos("mode(SGBM)", ctrl)
        texture   = cv2.getTrackbarPos("texture(BM)", ctrl)
        w_lam     = max(1, cv2.getTrackbarPos("wls lambda x1k", ctrl)) * 1000
        w_sig     = max(1, cv2.getTrackbarPos("wls sigma x10", ctrl)) / 10.0
        bi_med    = cv2.getTrackbarPos("bi median", ctrl)
        bi_d      = cv2.getTrackbarPos("bi radius d", ctrl)
        bi_sig    = cv2.getTrackbarPos("bi sigma", ctrl)

        # Check if params changed
        new_params = {
            "minDisparity":      min_disp,
            "numDisparities":    num_disp,
            "blockSize":         block,
            "preFilterCap":      pre_cap,
            "P1_mult":           p1_m,
            "P2_mult":           p2_m,
            "P1":                p1_m * 3 * block**2,
            "P2":                p2_m * 3 * block**2,
            "uniquenessRatio":   uniq,
            "speckleWindowSize": spk_win,
            "speckleRange":      spk_range,
            "disp12MaxDiff":     d12,
            "mode":              mode,
            "textureThreshold":  texture,
            "wls_lambda":        w_lam,
            "wls_sigma":         w_sig,
            "bi_median":         bi_med,
            "bi_d":              bi_d,
            "bi_sigma":          bi_sig,
        }

        if new_params != params:
            params = new_params
            proc.update_params(params)

        # Process
        disp_color, depth_map, rect_l = proc.process(frame_l, frame_r)

        # FPS
        frame_count += 1
        if time.time() - fps_time >= 1.0:
            fps = frame_count / (time.time() - fps_time)
            frame_count = 0
            fps_time = time.time()

        # Draw params panel on left image
        panel = rect_l.copy()
        draw_params_panel(panel, params, fps, proc.use_wls, use_bm)

        display = cv2.hconcat([panel, disp_color])
        cv2.imshow(win, display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            save_depth_params(params)
        elif key == ord('r'):
            params = get_sgbm_defaults()
            proc.update_params(params)
            cv2.setTrackbarPos("minDisp +50", ctrl, params["minDisparity"] + 50)
            cv2.setTrackbarPos("numDisp x16", ctrl, params["numDisparities"] // 16)
            cv2.setTrackbarPos("blockSize",   ctrl, params["blockSize"])
            cv2.setTrackbarPos("preFilterCap",ctrl, params.get("preFilterCap", 31))
            cv2.setTrackbarPos("uniqueness",  ctrl, params["uniquenessRatio"])
            cv2.setTrackbarPos("speckleWin",  ctrl, params["speckleWindowSize"])
            cv2.setTrackbarPos("speckleRng",  ctrl, params["speckleRange"])
            cv2.setTrackbarPos("d12MaxDiff",  ctrl, params["disp12MaxDiff"] + 1)
            cv2.setTrackbarPos("P1 mult",     ctrl, params["P1_mult"])
            cv2.setTrackbarPos("P2 mult",     ctrl, params["P2_mult"])
            cv2.setTrackbarPos("mode(SGBM)",  ctrl, params["mode"])
            cv2.setTrackbarPos("texture(BM)", ctrl, params["textureThreshold"])
            cv2.setTrackbarPos("wls lambda x1k", ctrl, params["wls_lambda"] // 1000)
            cv2.setTrackbarPos("wls sigma x10",  ctrl, int(params["wls_sigma"] * 10))
            cv2.setTrackbarPos("bi median", ctrl, params["bi_median"])
            cv2.setTrackbarPos("bi radius d", ctrl, params["bi_d"])
            cv2.setTrackbarPos("bi sigma", ctrl, params["bi_sigma"])
            print("  ↺ Reset to defaults")
        elif key == ord('w'):
            use_wls = not use_wls if HAS_WLS else False
            proc = DepthProcessor(calib, params, use_wls=use_wls, use_bm=use_bm)
            print(f"  Filter: {'WLS' if use_wls else 'bilateral'}")
        elif key == ord('b'):
            use_bm = not use_bm
            proc = DepthProcessor(calib, params, use_wls=use_wls, use_bm=use_bm)
            print(f"  Matcher: {'StereoBM (fast)' if use_bm else 'StereoSGBM (quality)'}")

    cap.stop()
    cv2.destroyAllWindows()

    # Auto-save on quit so tuned params are never lost
    save_depth_params(params)
    print("  ✓ Parameters auto-saved on exit")
    print("\n  Next: python 06_live_depth.py")


if __name__ == "__main__":
    main()
