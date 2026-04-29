#!/usr/bin/env python3
"""
07b_ros2_bridge.py — Run this INSIDE Docker.

Connects to the host's frame sender over TCP, receives rectified left
and right stereo images, and publishes them as ROS 2 topics.
RTAB-Map runs in STEREO mode and computes its own depth.

USAGE (inside Docker):
    source /opt/ros/jazzy/setup.bash
    cd /root/.ros/stereo_vision_tutorial
    python3 07b_ros2_bridge.py

The host must already be running: python 07a_frame_sender.py
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import cv2
import numpy as np
import socket
import struct
import json
import threading


class FrameReceiver:
    """Connects to host TCP server and receives stereo frame pairs."""

    def __init__(self, host='127.0.0.1', port=9999):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        print(f"  Connecting to frame sender at {host}:{port}...")
        self.sock.connect((host, port))
        print(f"  ✓ Connected!")

        # Receive calibration data
        calib_size = struct.unpack('>I', self._recv_exact(4))[0]
        calib_json = self._recv_exact(calib_size).decode('utf-8')
        self.calib = json.loads(calib_json)
        print(f"  ✓ Received calibration: {self.calib['width']}x{self.calib['height']}")

    def _recv_exact(self, n):
        data = b''
        while len(data) < n:
            chunk = self.sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError("Connection closed")
            data += chunk
        return data

    def recv_frame(self):
        """Receive one stereo frame pair."""
        header = self._recv_exact(8)
        left_size, right_size = struct.unpack('>II', header)

        left_bytes = self._recv_exact(left_size)
        right_bytes = self._recv_exact(right_size)

        left_img = cv2.imdecode(np.frombuffer(left_bytes, np.uint8), cv2.IMREAD_COLOR)
        right_img = cv2.imdecode(np.frombuffer(right_bytes, np.uint8), cv2.IMREAD_COLOR)

        return left_img, right_img

    def close(self):
        self.sock.close()


class StereoBridge(Node):
    def __init__(self):
        super().__init__('stereo_bridge')

        self.bridge = CvBridge()

        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Publishers for stereo mode
        self.pub_left = self.create_publisher(Image, '/stereo/left/image_rect', qos)
        self.pub_right = self.create_publisher(Image, '/stereo/right/image_rect', qos)
        self.pub_left_info = self.create_publisher(CameraInfo, '/stereo/left/camera_info', qos)
        self.pub_right_info = self.create_publisher(CameraInfo, '/stereo/right/camera_info', qos)

        # Connect to host
        self.receiver = FrameReceiver(host='127.0.0.1', port=9999)
        cal = self.receiver.calib

        # Build CameraInfo for LEFT camera (from P1)
        P1 = cal['P1']
        self.left_info = CameraInfo()
        self.left_info.header.frame_id = 'base_link'
        self.left_info.width = cal['width']
        self.left_info.height = cal['height']
        self.left_info.distortion_model = "plumb_bob"
        self.left_info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        # K from P1
        self.left_info.k = [P1[0], 0.0, P1[2],
                            0.0, P1[5], P1[6],
                            0.0, 0.0, 1.0]
        self.left_info.r = [1.0, 0.0, 0.0,
                            0.0, 1.0, 0.0,
                            0.0, 0.0, 1.0]
        self.left_info.p = [float(x) for x in P1]

        # Build CameraInfo for RIGHT camera (from P2)
        P2 = cal['P2']
        self.right_info = CameraInfo()
        self.right_info.header.frame_id = 'base_link'
        self.right_info.width = cal['width']
        self.right_info.height = cal['height']
        self.right_info.distortion_model = "plumb_bob"
        self.right_info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        # K from P2 (same fx/fy/cx/cy as P1 for rectified stereo)
        self.right_info.k = [P2[0], 0.0, P2[2],
                             0.0, P2[5], P2[6],
                             0.0, 0.0, 1.0]
        self.right_info.r = [1.0, 0.0, 0.0,
                             0.0, 1.0, 0.0,
                             0.0, 0.0, 1.0]
        self.right_info.p = [float(x) for x in P2]

        # Print for debugging
        self.get_logger().info(f"LEFT  P1: fx={P1[0]:.1f} fy={P1[5]:.1f} cx={P1[2]:.1f} cy={P1[6]:.1f} Tx={P1[3]:.4f}")
        self.get_logger().info(f"RIGHT P2: fx={P2[0]:.1f} fy={P2[5]:.1f} cx={P2[2]:.1f} cy={P2[6]:.1f} Tx={P2[3]:.4f}")
        baseline = abs(P2[3] / P2[0]) if P2[0] != 0 else 0
        self.get_logger().info(f"Baseline: {baseline*1000:.1f} mm")

        self.frame_count = 0
        self._running = True

        self._thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._thread.start()

        self.get_logger().info("Stereo Bridge started! Publishing left+right images.")

    def _recv_loop(self):
        while self._running:
            try:
                left_img, right_img = self.receiver.recv_frame()
            except Exception as e:
                self.get_logger().error(f"Frame receive error: {e}")
                break

            now = self.get_clock().now().to_msg()

            # Left Image
            msg_left = self.bridge.cv2_to_imgmsg(left_img, encoding="bgr8")
            msg_left.header.stamp = now
            msg_left.header.frame_id = 'base_link'

            # Right Image
            msg_right = self.bridge.cv2_to_imgmsg(right_img, encoding="bgr8")
            msg_right.header.stamp = now
            msg_right.header.frame_id = 'base_link'

            # Camera Info
            self.left_info.header.stamp = now
            self.right_info.header.stamp = now

            # Publish all four
            self.pub_left.publish(msg_left)
            self.pub_right.publish(msg_right)
            self.pub_left_info.publish(self.left_info)
            self.pub_right_info.publish(self.right_info)

            self.frame_count += 1
            if self.frame_count % 10 == 0:
                self.get_logger().info(f"Published {self.frame_count} stereo pairs")

    def stop(self):
        self._running = False


def main(args=None):
    rclpy.init(args=args)
    node = StereoBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.stop()
    node.receiver.close()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
