#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu

import math
import numpy as np
from tf_transformations import euler_from_quaternion, quaternion_from_euler
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster


class MobobotEKF(Node):
    def __init__(self):
        super().__init__("mobo_bot_ekf")

        self.odom_subscriber = self.create_subscription(
            Odometry, "/odom", self.update_odom_measurement, 10)

        self.imu_subscriber = self.create_subscription(
            Imu, "/imu/data", self.update_imu_measurement, 10)

        self.odom_filter_publisher = self.create_publisher(
            Odometry, "/odom/filtered", 10)
        
        self.tf_broadcaster = TransformBroadcaster(self)

        # ===== EKF STATE =====
        self.xEst = np.zeros((5, 1))   # [x, y, yaw, v, w]
        self.PEst = np.eye(5) * 1e-5

        # ===== Noise =====
        self.Q = np.diag([1e-3, 1e-3, 1e-5, 1e-3, 1e-5]) # [x, y, yaw, v, w]
        self.R = np.diag([1e-5, 1e-5, 1e-5])  # v_odom, w_odom, yaw_imu

        self.freq = 40
        self.DT = 1.0/self.freq

        # Measurements
        self.v_odom = 0.0
        self.w_odom = 0.0
        self.yaw_imu = 0.0
        self.w_imu = 0.0
        self.a_imu = 0.0

        self.timer = self.create_timer(self.DT, self.ekf)

        self.get_logger().info("mobo_bot_ekf node has started successfully.")

    # ================= CALLBACKS =================

    def update_odom_measurement(self, msg: Odometry):
        self.v_odom = msg.twist.twist.linear.x
        self.w_odom = msg.twist.twist.angular.z

    def update_imu_measurement(self, msg: Imu):
        q = msg.orientation
        _, _, self.yaw_imu = euler_from_quaternion(
            [q.x, q.y, q.z, q.w])

        self.w_imu = msg.angular_velocity.z
        self.a_imu = msg.linear_acceleration.x

    # ================= EKF =================

    def ekf(self):
        u = np.array([[self.w_imu],
                      [self.a_imu]])

        z = np.array([[self.v_odom],
                      [self.w_odom],
                      [self.yaw_imu]])

        self.xEst, self.PEst = self.ekf_estimation(
            self.xEst, self.PEst, z, u)

        self.publish_filtered_odom()

    # ================= MODELS =================

    def motion_model(self, x, u):
        yaw = x[2, 0]
        w = u[0, 0]
        a = u[1, 0]

        F = np.array([
            [1, 0, 0, self.DT * math.cos(yaw), 0],
            [0, 1, 0, self.DT * math.sin(yaw), 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0]
        ])

        B = np.array([
            [0, 0.5 * self.DT**2 * math.cos(yaw)],
            [0, 0.5 * self.DT**2 * math.sin(yaw)],
            [self.DT, 0],
            [0, self.DT],
            [1, 0]
        ])

        return F @ x + B @ u

    def observation_model(self, x):
        H = self.jacob_h()
        return H @ x

    # ================= JACOBIANS =================

    def jacob_f(self, x, u):
        yaw = x[2, 0]
        v = x[3, 0]
        a = u[1, 0]

        jF = np.array([
            [1, 0, -self.DT*(v + 0.5*a*self.DT)*math.sin(yaw), self.DT*math.cos(yaw), 0],
            [0, 1,  self.DT*(v + 0.5*a*self.DT)*math.cos(yaw), self.DT*math.sin(yaw), 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0]
        ])

        return jF

    def jacob_h(self):
        return np.array([
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
            [0, 0, 1, 0, 0]
        ])

    # ================= EKF CORE =================

    def ekf_estimation(self, xEst, PEst, z, u):
        # Predict
        xPred = self.motion_model(xEst, u)
        jF = self.jacob_f(xEst, u)
        PPred = jF @ PEst @ jF.T + self.Q

        # Update
        jH = self.jacob_h()
        zPred = self.observation_model(xPred)
        y = z - zPred
        y[2, 0] = self.normalize_angle(y[2, 0])

        S = jH @ PPred @ jH.T + self.R
        K = PPred @ jH.T @ np.linalg.inv(S)

        xEst = xPred + K @ y
        xEst[2, 0] = self.normalize_angle(xEst[2, 0])
        PEst = (np.eye(5) - K @ jH) @ PPred

        return xEst, PEst

    # ================= UTIL =================

    def normalize_angle(self, angle):
        return (angle + math.pi) % (2 * math.pi) - math.pi

    def publish_filtered_odom(self):
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "odom"

        msg.pose.pose.position.x = self.xEst[0, 0]
        msg.pose.pose.position.y = self.xEst[1, 0]

        q = quaternion_from_euler(0, 0, self.xEst[2, 0])
        msg.pose.pose.orientation.x = q[0]
        msg.pose.pose.orientation.y = q[1]
        msg.pose.pose.orientation.z = q[2]
        msg.pose.pose.orientation.w = q[3]

        msg.twist.twist.linear.x = self.xEst[3, 0]
        msg.twist.twist.angular.z = self.xEst[4, 0]

        self.odom_filter_publisher.publish(msg)

    def publish_odom_tf(self):
      t = TransformStamped()

      t.header.stamp = self.get_clock().now().to_msg()
      t.header.frame_id = "odom"
      t.child_frame_id = "base_link"

      # Translation
      t.transform.translation.x = self.xEst[0, 0]
      t.transform.translation.y = self.xEst[1, 0]
      t.transform.translation.z = 0.0

      # Rotation (yaw only)
      q = quaternion_from_euler(0.0, 0.0, self.xEst[2, 0])
      t.transform.rotation.x = q[0]
      t.transform.rotation.y = q[1]
      t.transform.rotation.z = q[2]
      t.transform.rotation.w = q[3]

      self.tf_broadcaster.sendTransform(t)


def main(args=None):
    rclpy.init(args=args)
    node = MobobotEKF()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()