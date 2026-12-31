#!/usr/bin/env python3
"""
通用 K x K (2x2 / 3x3 / 4x4) 模块化无人船四边磁铁平方反比磁力物理节点 (swarm_magnetic_docking.py)
"""

import math
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from ros_gz_interfaces.msg import Entity, EntityWrench
from std_msgs.msg import Int32


def quat_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


class SwarmMagneticDockingNode(Node):
    def __init__(self) -> None:
        super().__init__("swarm_magnetic_docking")

        self.declare_parameter("grid_size", 3)
        self.declare_parameter("k_mag", 0.055)
        self.declare_parameter("d0", 0.035)
        self.declare_parameter("f_max_pair", 22.0)
        self.declare_parameter("cutoff_dist", 0.65)

        self.grid_size = int(self.get_parameter("grid_size").value)
        self.n = self.grid_size * self.grid_size
        self.target_edges = 2 * self.grid_size * (self.grid_size - 1)
        self.k_mag = float(self.get_parameter("k_mag").value)
        self.d0 = float(self.get_parameter("d0").value)
        self.f_max_pair = float(self.get_parameter("f_max_pair").value)
        self.cutoff_dist = float(self.get_parameter("cutoff_dist").value)

        self.local_mags = np.array(
            [
                [ 0.302,  0.16], [ 0.302, -0.16],
                [-0.302,  0.16], [-0.302, -0.16],
                [ 0.16,  0.302], [-0.16,  0.302],
                [ 0.16, -0.302], [-0.16, -0.302],
            ],
            dtype=np.float64,
        )

        self.states: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for i in range(self.n):
            self.create_subscription(
                Odometry,
                f"/swarm/usv_{i}/gt_odom",
                lambda msg, idx=i: self._odom_cb(idx, msg),
                10,
            )

        self.pub_wrench = self.create_publisher(EntityWrench, "/world/swarm_3x3_world/wrench/persistent", 10)
        self.pub_clear = self.create_publisher(Entity, "/world/swarm_3x3_world/wrench/clear", 10)
        self.pub_edges = self.create_publisher(Int32, "/swarm/docked_edges", 10)

        self.tick = 0
        self.create_timer(0.02, self.step)
        self.get_logger().info(
            f"Swarm magnetic physics active for {self.grid_size}x{self.grid_size} ({self.n} USVs, target {self.target_edges} edges)"
        )

    def _odom_cb(self, idx: int, msg: Odometry) -> None:
        p = msg.pose.pose.position
        o = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        pos = np.array([p.x, p.y], dtype=np.float64)
        R2 = quat_to_rotmat(o.x, o.y, o.z, o.w)[:2, :2]
        vel = np.array([v.x, v.y], dtype=np.float64)
        self.states[idx] = (pos, R2, vel)

    def step(self) -> None:
        if len(self.states) < 2:
            return

        indices = sorted(self.states.keys())
        m = len(indices)
        pos_arr = np.array([self.states[i][0] for i in indices])
        vel_arr = np.array([self.states[i][2] for i in indices])
        mags_w = np.empty((m, 8, 2), dtype=np.float64)
        r_arm = np.empty((m, 8, 2), dtype=np.float64)
        for k, idx in enumerate(indices):
            R2 = self.states[idx][1]
            arms = self.local_mags @ R2.T
            r_arm[k] = arms
            mags_w[k] = pos_arr[k] + arms

        forces = np.zeros((m, 2), dtype=np.float64)
        torques = np.zeros(m, dtype=np.float64)
        docked_edges = 0

        broad_cutoff = self.cutoff_dist + 0.90
        for a in range(m):
            for b in range(a + 1, m):
                center_dist = float(np.linalg.norm(pos_arr[b] - pos_arr[a]))
                if center_dist > broad_cutoff:
                    continue

                diff = mags_w[b][None, :, :] - mags_w[a][:, None, :]
                dist = np.linalg.norm(diff, axis=2)
                min_d = float(dist.min())

                if min_d < 0.055 and center_dist < 0.68:
                    docked_edges += 1

                mask = dist < self.cutoff_dist
                if not np.any(mask):
                    continue

                f_scalar = np.minimum(self.f_max_pair, self.k_mag / ((dist + self.d0) ** 2))
                f_scalar = np.where(mask, f_scalar, 0.0)
                inv_d = np.where(dist > 1e-4, 1.0 / np.maximum(dist, 1e-4), 0.0)
                f_vec = diff * (f_scalar * inv_d)[:, :, None]

                fa_per_mag = f_vec.sum(axis=1)
                fb_per_mag = -f_vec.sum(axis=0)

                forces[a] += fa_per_mag.sum(axis=0)
                forces[b] += fb_per_mag.sum(axis=0)
                torques[a] += float(np.sum(r_arm[a, :, 0] * fa_per_mag[:, 1] - r_arm[a, :, 1] * fa_per_mag[:, 0]))
                torques[b] += float(np.sum(r_arm[b, :, 0] * fb_per_mag[:, 1] - r_arm[b, :, 1] * fb_per_mag[:, 0]))

                if min_d < 0.08:
                    f_damp = 5.0 * (vel_arr[b] - vel_arr[a])
                    forces[a] += f_damp
                    forces[b] -= f_damp

        for k, idx in enumerate(indices):
            ent = Entity()
            ent.name = f"usv_{idx}"
            ent.type = Entity.MODEL
            self.pub_clear.publish(ent)

            fx, fy = float(forces[k, 0]), float(forces[k, 1])
            tz = float(torques[k])
            if abs(fx) > 1e-3 or abs(fy) > 1e-3 or abs(tz) > 1e-4:
                ew = EntityWrench()
                ew.entity = ent
                ew.wrench.force.x = fx
                ew.wrench.force.y = fy
                ew.wrench.torque.z = tz
                self.pub_wrench.publish(ew)

        msg_e = Int32()
        msg_e.data = docked_edges
        self.pub_edges.publish(msg_e)

        self.tick += 1
        if self.tick % 50 == 0:
            self.get_logger().info(f"Swarm magnetic links docked: {docked_edges} / {self.target_edges} edges")


def main() -> None:
    rclpy.init()
    node = SwarmMagneticDockingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()