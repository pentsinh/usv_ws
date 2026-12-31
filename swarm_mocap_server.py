#!/usr/bin/env python3
"""
通用 K x K (2x2 / 3x3 / 4x4) 无人船集群顶部视觉动捕解算节点 (swarm_mocap_server.py)
"""

import math
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def quat_to_yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def yaw_to_quat(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


class SwarmMocapServerNode(Node):
    def __init__(self) -> None:
        super().__init__("swarm_mocap_server")

        self.declare_parameter("grid_size", 3)
        self.grid_size = int(self.get_parameter("grid_size").value)
        self.n = self.grid_size * self.grid_size
        self.marker_size = 0.46
        self.marker_offset_b = np.array([0.0, 0.0, 0.201], dtype=np.float64)

        self.t_W_C = np.array([0.0, 0.0, 10.5], dtype=np.float64)
        self.R_W_C = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)

        self.K = np.array([[800.0, 0.0, 800.0], [0.0, 800.0, 800.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.D = np.zeros(5, dtype=np.float64)
        self.has_cam_info = False

        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        if hasattr(cv2.aruco, "ArucoDetector"):
            self.aruco_params = cv2.aruco.DetectorParameters()
            self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
        else:
            self.aruco_params = cv2.aruco.DetectorParameters_create()
            self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self.detector = None

        half = self.marker_size * 0.5
        self.obj_pts = np.array(
            [[half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0], [-half, half, 0.0]],
            dtype=np.float64,
        )

        self.tracks: dict[int, dict] = {}
        self.gt_xy: dict[int, np.ndarray] = {}
        self.goal_pose: tuple[float, float, float] | None = None
        self.moving_lattice: tuple[float, float, float, float] | None = None

        self.create_subscription(CameraInfo, "/mocap/cam_top/camera_info", self._cam_info_cb, 10)
        self.create_subscription(Image, "/mocap/cam_top/image", self._image_cb, 10)
        self.create_subscription(PoseStamped, "/swarm/target_pose", self._goal_cb, 10)
        self.create_subscription(PoseStamped, "/swarm/moving_lattice", self._lattice_cb, 10)

        self.odom_pubs = {}
        self.pose_pubs = {}
        for i in range(self.n):
            self.odom_pubs[i] = self.create_publisher(Odometry, f"/mocap/swarm/usv_{i}/odom", 10)
            self.pose_pubs[i] = self.create_publisher(PoseStamped, f"/mocap/swarm/usv_{i}/pose", 10)
            self.create_subscription(
                Odometry, f"/swarm/usv_{i}/gt_odom", lambda msg, idx=i: self._gt_cb(idx, msg), 10
            )

        self.dbg_pub = self.create_publisher(Image, "/mocap/swarm/debug_image", 10)
        self.get_logger().info(
            f"Swarm {self.grid_size}x{self.grid_size} MoCap server started (N={self.n}, OpenCV {cv2.__version__})."
        )

    def _cam_info_cb(self, msg: CameraInfo) -> None:
        if not self.has_cam_info and len(msg.k) == 9 and msg.k[0] > 0.0:
            self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            self.D = np.array(msg.d, dtype=np.float64) if len(msg.d) > 0 else np.zeros(5, dtype=np.float64)
            self.has_cam_info = True

    def _gt_cb(self, idx: int, msg: Odometry) -> None:
        p = msg.pose.pose.position
        self.gt_xy[idx] = np.array([p.x, p.y], dtype=np.float64)

    def _goal_cb(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        self.goal_pose = (float(p.x), float(p.y), quat_to_yaw(msg.pose.orientation))

    def _lattice_cb(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        self.moving_lattice = (float(p.x), float(p.y), float(p.z), quat_to_yaw(msg.pose.orientation))

    def _project_world(self, x: float, y: float, z: float = 0.08):
        p_C = self.R_W_C.T @ (np.array([x, y, z], dtype=np.float64) - self.t_W_C)
        if p_C[2] <= 0.1:
            return None
        uv = self.K @ (p_C / p_C[2])
        return int(round(uv[0])), int(round(uv[1]))

    def _draw_overlay_lattice(self, bgr: np.ndarray) -> None:
        k = self.grid_size
        if self.goal_pose is not None:
            gx, gy, gth = self.goal_pose
            c, s = math.cos(gth), math.sin(gth)
            half = 0.5 * k * 0.606
            corners_local = [(-half, -half), (half, -half), (half, half), (-half, half)]
            pts = [self._project_world(gx + c * lx - s * ly, gy + s * lx + c * ly) for lx, ly in corners_local]
            if all(p is not None for p in pts):
                cv2.polylines(bgr, [np.array(pts, dtype=np.int32)], True, (0, 240, 80), 4, cv2.LINE_AA)
            c_uv = self._project_world(gx, gy)
            if c_uv is not None:
                cv2.drawMarker(bgr, c_uv, (0, 240, 80), cv2.MARKER_CROSS, 28, 3)
                cv2.putText(bgr, f"GOAL {k}x{k}", (c_uv[0] - 65, max(80, c_uv[1] - 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 240, 80), 3, cv2.LINE_AA)

        if self.moving_lattice is not None:
            lx, ly, scale, lth = self.moving_lattice
            c, s = math.cos(lth), math.sin(lth)
            for r in range(k):
                for col in range(k):
                    dx = (r - 0.5 * (k - 1)) * 0.606 * scale
                    dy = (col - 0.5 * (k - 1)) * 0.606 * scale
                    uv = self._project_world(lx + c * dx - s * dy, ly + s * dx + c * dy)
                    if uv is not None:
                        cv2.circle(bgr, uv, 9, (255, 220, 0), 3, cv2.LINE_AA)
            if self.goal_pose is not None:
                u1 = self._project_world(lx, ly)
                u2 = self._project_world(self.goal_pose[0], self.goal_pose[1])
                if u1 and u2:
                    cv2.line(bgr, u1, u2, (255, 220, 0), 3, cv2.LINE_AA)

    def _solve_marker(self, corners_2d: np.ndarray):
        img_pts = corners_2d.reshape(4, 2).astype(np.float64)
        n_sols, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            self.obj_pts, img_pts, self.K, self.D, flags=cv2.SOLVEPNP_IPPE
        )
        if n_sols == 0:
            return None
        best = None
        best_z_up = -2.0
        for rv, tv in zip(rvecs, tvecs):
            R_C_M, _ = cv2.Rodrigues(rv)
            R_W_M = self.R_W_C @ R_C_M
            z_up = float(R_W_M[2, 2])
            if z_up > best_z_up:
                best_z_up = z_up
                t_W_M = self.t_W_C + self.R_W_C @ tv.reshape(3)
                best = (t_W_M, R_W_M, rv, tv)
        return best

    def _publish_boat(self, idx: int, stamp, pos: np.ndarray, yaw: float, vel: np.ndarray, wz: float) -> None:
        qx, qy, qz, qw = yaw_to_quat(yaw)
        pmsg = PoseStamped()
        pmsg.header.stamp = stamp
        pmsg.header.frame_id = "world"
        pmsg.pose.position.x, pmsg.pose.position.y, pmsg.pose.position.z = float(pos[0]), float(pos[1]), float(pos[2])
        pmsg.pose.orientation.x, pmsg.pose.orientation.y, pmsg.pose.orientation.z, pmsg.pose.orientation.w = qx, qy, qz, qw
        self.pose_pubs[idx].publish(pmsg)

        omsg = Odometry()
        omsg.header = pmsg.header
        omsg.child_frame_id = f"usv_{idx}/base_link"
        omsg.pose.pose = pmsg.pose
        omsg.twist.twist.linear.x, omsg.twist.twist.linear.y, omsg.twist.twist.angular.z = float(vel[0]), float(vel[1]), float(wz)
        self.odom_pubs[idx].publish(omsg)

    def _image_cb(self, msg: Image) -> None:
        channels = 3 if msg.encoding in ("rgb8", "bgr8") else 1
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, channels))
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else img.copy()
        gray = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))

        if self.detector is not None:
            corners_list, ids, _ = self.detector.detectMarkers(gray)
        else:
            corners_list, ids, _ = cv2.aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)

        now_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        detected_ids = set()

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(bgr, corners_list, ids)
            for corners, mid_arr in zip(corners_list, ids):
                mid = int(mid_arr[0])
                if not (0 <= mid < self.n):
                    continue
                sol = self._solve_marker(corners)
                if sol is None:
                    continue
                t_W_M, R_W_M, rv, tv = sol
                t_body = t_W_M - R_W_M @ self.marker_offset_b
                yaw = math.atan2(float(R_W_M[1, 0]), float(R_W_M[0, 0]))

                prev = self.tracks.get(mid)
                if prev is not None:
                    dt = now_sec - prev["t"]
                    if 0.005 < dt < 0.5:
                        raw_v = (t_body[:2] - prev["pos"][:2]) / dt
                        raw_wz = wrap_angle(yaw - prev["yaw"]) / dt
                        vel = 0.65 * prev["vel"] + 0.35 * np.clip(raw_v, -2.5, 2.5)
                        wz = 0.65 * prev["wz"] + 0.35 * max(-4.0, min(4.0, raw_wz))
                    else:
                        vel, wz = prev["vel"] * 0.5, prev["wz"] * 0.5
                else:
                    vel, wz = np.zeros(2, dtype=np.float64), 0.0

                self.tracks[mid] = {"pos": t_body, "yaw": yaw, "vel": vel, "wz": wz, "t": now_sec}
                detected_ids.add(mid)
                self._publish_boat(mid, msg.header.stamp, t_body, yaw, vel, wz)
                cv2.drawFrameAxes(bgr, self.K, self.D, rv, tv, 0.25)

        for i in range(self.n):
            if i in detected_ids:
                continue
            tr = self.tracks.get(i)
            if tr is not None:
                age = now_sec - tr["t"]
                if 0.0 < age < 0.5:
                    pred_pos = tr["pos"].copy()
                    pred_pos[:2] += tr["vel"] * age
                    pred_yaw = wrap_angle(tr["yaw"] + tr["wz"] * age)
                    self._publish_boat(i, msg.header.stamp, pred_pos, pred_yaw, tr["vel"] * 0.8, tr["wz"] * 0.8)

        self._draw_overlay_lattice(bgr)

        errs = [float(np.linalg.norm(self.tracks[i]["pos"][:2] - self.gt_xy[i])) * 100.0
                for i in detected_ids if i in self.gt_xy]
        err_str = f"Mean XY Err vs GT: {np.mean(errs):.1f} cm" if errs else "Waiting GT..."
        color = (0, 230, 0) if len(detected_ids) == self.n else (0, 180, 255)
        cv2.putText(bgr, f"{self.grid_size}x{self.grid_size} MoCap: {len(detected_ids)}/{self.n} | {err_str}",
                    (22, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.10, color, 3, cv2.LINE_AA)

        bgr_small = cv2.resize(bgr, (800, 800), interpolation=cv2.INTER_AREA)
        dbg = Image()
        dbg.header = msg.header
        dbg.height, dbg.width = bgr_small.shape[:2]
        dbg.encoding = "rgb8"
        dbg.is_bigendian = False
        dbg.step = dbg.width * 3
        dbg.data = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2RGB).tobytes()
        self.dbg_pub.publish(dbg)


def main() -> None:
    rclpy.init()
    node = SwarmMocapServerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()