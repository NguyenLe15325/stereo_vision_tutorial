#!/usr/bin/env python3
"""
07a_frame_sender.py — Run this on the HOST (Raspberry Pi OS).

Captures stereo frames, rectifies them, and sends BOTH rectified images
over TCP to the Docker container. RTAB-Map will compute its own depth.

USAGE:  python 07a_frame_sender.py
"""

import cv2
import numpy as np
import socket
import struct
import time
import json
import sys
import os

# Add parent dir to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stereo_utils import load_stereo_calibration, load_sgbm_params, init_stereo_cameras, DEFAULT_SIZE

import threading


class StereoCaptureLite:
    """Threaded stereo capture — just rectifies, no depth computation."""

    def __init__(self, calib, size=DEFAULT_SIZE):
        self.cam_left, self.cam_right = init_stereo_cameras(size)
        self.map_lx = calib["map_left_x"]
        self.map_ly = calib["map_left_y"]
        self.map_rx = calib["map_right_x"]
        self.map_ry = calib["map_right_y"]

        self.frame_left = None
        self.frame_right = None
        self.lock = threading.Lock()
        self.running = True

        # Grab initial frames
        self.frame_left = self.cam_left.capture_array("main")
        self.frame_right = self.cam_right.capture_array("main")

        self.thread = threading.Thread(target=self._grab_loop, daemon=True)
        self.thread.start()
        time.sleep(0.5)

    def _grab_loop(self):
        while self.running:
            fl = self.cam_left.capture_array("main")
            fr = self.cam_right.capture_array("main")
            with self.lock:
                self.frame_left = fl
                self.frame_right = fr

    def read_rectified(self):
        """Get rectified frame pair."""
        with self.lock:
            fl = self.frame_left.copy()
            fr = self.frame_right.copy()
        rect_l = cv2.remap(fl, self.map_lx, self.map_ly, cv2.INTER_LINEAR)
        rect_r = cv2.remap(fr, self.map_rx, self.map_ry, cv2.INTER_LINEAR)
        return rect_l, rect_r

    def stop(self):
        self.running = False
        self.thread.join(timeout=2)
        self.cam_left.stop()
        self.cam_right.stop()


def main():
    print("=" * 60)
    print("  Stereo Frame Sender (HOST side)")
    print("=" * 60)

    calib = load_stereo_calibration()
    cap = StereoCaptureLite(calib)

    # Get calibration data for CameraInfo
    P1 = calib['P1']
    P2 = calib['P2']
    h, w = calib['map_left_x'].shape[:2]

    calib_data = {
        'width': int(w),
        'height': int(h),
        'P1': P1.flatten().tolist(),
        'P2': P2.flatten().tolist(),
    }
    calib_bytes = json.dumps(calib_data).encode('utf-8')

    # TCP server
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(('0.0.0.0', 9999))
    server.listen(1)
    print(f"  Waiting for Docker container to connect on port 9999...")

    conn, addr = server.accept()
    print(f"  ✓ Connected by {addr}")

    # Send calibration
    conn.sendall(struct.pack('>I', len(calib_bytes)))
    conn.sendall(calib_bytes)
    print(f"  ✓ Sent calibration data ({len(calib_bytes)} bytes)")

    frame_count = 0
    fps_time = time.time()

    try:
        while True:
            rect_l, rect_r = cap.read_rectified()

            # Encode both as JPEG
            _, left_jpg = cv2.imencode('.jpg', rect_l, [cv2.IMWRITE_JPEG_QUALITY, 85])
            _, right_jpg = cv2.imencode('.jpg', rect_r, [cv2.IMWRITE_JPEG_QUALITY, 85])
            left_bytes = left_jpg.tobytes()
            right_bytes = right_jpg.tobytes()

            # Send: [left_size][right_size][left_data][right_data]
            header = struct.pack('>II', len(left_bytes), len(right_bytes))
            conn.sendall(header)
            conn.sendall(left_bytes)
            conn.sendall(right_bytes)

            frame_count += 1
            if time.time() - fps_time >= 2.0:
                fps = frame_count / (time.time() - fps_time)
                print(f"  Sending at {fps:.1f} FPS ({frame_count} frames)")
                frame_count = 0
                fps_time = time.time()

    except (BrokenPipeError, ConnectionResetError):
        print("  Docker container disconnected.")
    except KeyboardInterrupt:
        print("  Stopped by user.")
    finally:
        conn.close()
        server.close()
        cap.stop()
        print("  Done!")


if __name__ == '__main__':
    main()
