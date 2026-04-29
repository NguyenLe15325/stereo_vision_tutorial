#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import cv2
import numpy as np
import time

from stereo_utils import StereoCapture, DepthProcessor, load_stereo_calibration, load_sgbm_params

class StereoPublisher(Node):
    def __init__(self):
        super().__init__('stereo_publisher')
        
        self.bridge = CvBridge()
        
        # Publishers — topic names match RTAB-Map's defaults so no remapping needed
        self.pub_left = self.create_publisher(Image, '/camera/rgb/image_rect_color', 10)
        self.pub_depth = self.create_publisher(Image, '/camera/depth_registered/image_raw', 10)
        self.pub_info = self.create_publisher(CameraInfo, '/camera/rgb/camera_info', 10)
        
        # Load calibration & processor
        self.calib = load_stereo_calibration()
        params = load_sgbm_params()
        self.cap = StereoCapture()
        self.proc = DepthProcessor(self.calib, params, use_wls=True, half_res=False, use_bm=False)
        
        # Pre-fill CameraInfo message
        self.cam_info = CameraInfo()
        self.cam_info.header.frame_id = 'base_link'
        h, w = self.proc.map_lx.shape[:2]
        self.cam_info.width = int(w)
        self.cam_info.height = int(h)
        
        # Set intrinsics and projection matrices from your calibration
        K = self.calib['K_left']
        P = self.calib['P1']
        self.cam_info.k = [float(x) for x in K.flatten()]
        self.cam_info.p = [float(x) for x in P.flatten()]
        self.cam_info.distortion_model = "plumb_bob"
        self.cam_info.d = [0.0, 0.0, 0.0, 0.0, 0.0]

        # Timer to run capture loop
        self.timer = self.create_timer(0.05, self.publish_frames) # 20 Hz
        self.frame_count = 0
        self.get_logger().info("Stereo ROS 2 Publisher Started! RTAB-Map should see data now.")

    def publish_frames(self):
        frame_l, frame_r = self.cap.read()
        if frame_l is None or frame_r is None:
            return
            
        disp_color, depth_map, rect_l = self.proc.process(frame_l, frame_r)
        
        # RTAB-Map expects depth in meters (32FC1) or millimeters (16UC1).
        # Your depth map is in meters, so we ensure it's float32
        depth_map_32f = depth_map.astype(np.float32)
        
        # Create timestamp
        now = self.get_clock().now().to_msg()
        
        # Left Image
        msg_left = self.bridge.cv2_to_imgmsg(rect_l, encoding="bgr8")
        msg_left.header.stamp = now
        msg_left.header.frame_id = 'base_link'
        
        # Depth Image
        msg_depth = self.bridge.cv2_to_imgmsg(depth_map_32f, encoding="32FC1")
        msg_depth.header.stamp = now
        msg_depth.header.frame_id = 'base_link'
        
        # Camera Info
        self.cam_info.header.stamp = now
        
        # Publish
        self.pub_left.publish(msg_left)
        self.pub_depth.publish(msg_depth)
        self.pub_info.publish(self.cam_info)
        
        self.frame_count += 1
        if self.frame_count % 20 == 0:
            self.get_logger().info(f"Published {self.frame_count} frames... (Width: {self.cam_info.width}, Height: {self.cam_info.height})")

def main(args=None):
    rclpy.init(args=args)
    node = StereoPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.cap.stop()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
