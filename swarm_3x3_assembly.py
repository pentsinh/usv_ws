#!/usr/bin/env python3
"""
通用 K x K (2x2 / 3x3 / 4x4) 磁吸无人船连续前向漏斗汇流规划器 (swarm_3x3_assembly.py)
支持通过参数 grid_size:=2 / 3 / 4 一键切换 4 船 / 9 船 / 16 船规模，
自动缩放收缩速率以匹配不同阵列角船力臂与速度预算。
"""

import math
import random
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry, Path as NavPath
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Float64, Int32


def quat_to_yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def yaw_to_quat(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def clip_norm(vec: np.ndarray, max_norm: float) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    if n > max_norm and n > 1e-9:
        return vec * (max_norm / n)
    return vec


def nearest_quarter_turn(current_yaw: float, grid_theta: float) -> float:
    diff = wrap_angle(current_yaw - grid_theta)
    k = round(diff / (0.5 * math.pi))
    return wrap_angle(grid_theta + k * 0.5 * math.pi)


def kinodynamic_min_time(
    pos: np.ndarray, vel: np.ndarray, goal: np.ndarray, v_max: float = 1.35, a_max: float = 1.95
) -> float:
    diff = goal - pos
    d = float(np.linalg.norm(diff))
    if d < 1e-3:
        return float(np.linalg.norm(vel)) / a_max
    u = diff / d
    v_par = float(np.dot(vel, u))
    v_perp = float(np.linalg.norm(vel - v_par * u))
    v0 = max(-v_max, min(v_max, v_par))

    if v0 < 0.0:
        t_brake = -v0 / a_max
        d_eff = d + 0.5 * v0 * v0 / a_max
        v_peak = min(v_max, math.sqrt(a_max * d_eff))
        d_acc = (v_peak * v_peak) / a_max
        t_par = t_brake + 2.0 * v_peak / a_max + max(0.0, d_eff - d_acc) / v_max
    else:
        d_stop = 0.5 * v0 * v0 / a_max
        if d < d_stop:
            t_par = v0 / a_max + 2.0 * math.sqrt((d_stop - d) / a_max)
        else:
            v_peak = min(v_max, math.sqrt(a_max * d + 0.5 * v0 * v0))
            d_acc = (v_peak * v_peak - v0 * v0) / (2.0 * a_max)
            d_dec = (v_peak * v_peak) / (2.0 * a_max)
            t_par = (v_peak - v0) / a_max + v_peak / a_max + max(0.0, d - d_acc - d_dec) / v_max
    return t_par + 0.35 * (v_perp / a_max)


def has_perfect_matching(adj: list[list[int]], n: int) -> bool:
    match_r = [-1] * n

    def dfs(u: int, seen: list[bool]) -> bool:
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                if match_r[v] == -1 or dfs(match_r[v], seen):
                    match_r[v] = u
                    return True
        return False

    for u in range(n):
        if not dfs(u, [False] * n):
            return False
    return True


def hungarian_min_cost(cost: np.ndarray) -> list[int]:
    n = cost.shape[0]
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=int)
    way = np.zeros(n + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = [0] * n
    for j in range(1, n + 1):
        ans[p[j] - 1] = j - 1
    return ans


def solve_minimax_assignment(time_mat: np.ndarray) -> tuple[float, list[int]]:
    n = time_mat.shape[0]
    vals = sorted(set(float(x) for x in time_mat.ravel()))
    lo, hi = 0, len(vals) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        thresh = vals[mid] + 1e-9
        adj = [[j for j in range(n) if time_mat[i, j] <= thresh] for i in range(n)]
        if has_perfect_matching(adj, n):
            hi = mid
        else:
            lo = mid + 1
    t_star = vals[lo]
    cost = np.where(time_mat <= t_star + 1e-5, time_mat ** 2, 1e6 + time_mat ** 2)
    assign = hungarian_min_cost(cost)
    return t_star, assign


def _det2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _lp1(lines: list[tuple[np.ndarray, np.ndarray]], line_no: int, radius: float, opt_v: np.ndarray, dir_opt: bool):
    pt, d = lines[line_no]
    dot_p = float(np.dot(pt, d))
    disc = dot_p * dot_p + radius * radius - float(np.dot(pt, pt))
    if disc < 0.0:
        return None
    sqrt_d = math.sqrt(disc)
    t_left, t_right = -dot_p - sqrt_d, -dot_p + sqrt_d
    for i in range(line_no):
        p_i, d_i = lines[i]
        denom = _det2(d, d_i)
        numer = _det2(d_i, pt - p_i)
        if abs(denom) <= 1e-7:
            if numer < 0.0:
                return None
            continue
        t = numer / denom
        if denom >= 0.0:
            t_right = min(t_right, t)
        else:
            t_left = max(t_left, t)
        if t_left > t_right:
            return None
    if dir_opt:
        t_opt = t_right if float(np.dot(opt_v, d)) > 0.0 else t_left
    else:
        t_opt = max(t_left, min(t_right, float(np.dot(d, opt_v - pt))))
    return pt + t_opt * d


def _lp2(lines: list[tuple[np.ndarray, np.ndarray]], radius: float, opt_v: np.ndarray, dir_opt: bool):
    if dir_opt:
        res = opt_v * radius
    elif float(np.dot(opt_v, opt_v)) > radius * radius:
        res = clip_norm(opt_v, radius)
    else:
        res = opt_v.copy()
    for i, (pt, d) in enumerate(lines):
        if _det2(d, pt - res) > 0.0:
            temp = _lp1(lines, i, radius, opt_v, dir_opt)
            if temp is None:
                return i, res
            res = temp
    return len(lines), res


def _lp3(lines: list[tuple[np.ndarray, np.ndarray]], begin_line: int, radius: float, res: np.ndarray) -> np.ndarray:
    dist = 0.0
    for i in range(begin_line, len(lines)):
        pt_i, d_i = lines[i]
        if _det2(d_i, pt_i - res) > dist:
            proj_lines: list[tuple[np.ndarray, np.ndarray]] = []
            for j in range(i):
                pt_j, d_j = lines[j]
                det = _det2(d_i, d_j)
                if abs(det) <= 1e-7:
                    if float(np.dot(d_i, d_j)) > 0.0:
                        continue
                    p_new = 0.5 * (pt_i + pt_j)
                else:
                    p_new = pt_i + (_det2(d_j, pt_i - pt_j) / det) * d_i
                d_new = d_j - d_i
                dn = float(np.linalg.norm(d_new))
                if dn > 1e-7:
                    proj_lines.append((p_new, d_new / dn))
            opt_dir = np.array([-d_i[1], d_i[0]], dtype=np.float64)
            _, cand = _lp2(proj_lines, radius, opt_dir, dir_opt=True)
            res = cand
            dist = _det2(d_i, pt_i - res)
    return res


def compute_orca_velocity(
    idx: int, positions: np.ndarray, velocities: np.ndarray, v_pref: np.ndarray,
    v_max: float, combined_radius: float, tau: float = 1.4,
) -> np.ndarray:
    if combined_radius <= 1e-4:
        return clip_norm(v_pref, v_max)
    p_i, v_i = positions[idx], velocities[idx]
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    n = positions.shape[0]
    inv_tau, inv_step = 1.0 / tau, 1.0 / 0.25
    c_b, s_b = math.cos(-0.043), math.sin(-0.043)
    v_pref_biased = np.array([c_b * v_pref[0] - s_b * v_pref[1], s_b * v_pref[0] + c_b * v_pref[1]], dtype=np.float64)

    for j in range(n):
        if j == idx:
            continue
        rel_p = positions[j] - p_i
        dist_sq = float(np.dot(rel_p, rel_p))
        if dist_sq > 14.0:
            continue
        rel_v = v_i - velocities[j]
        r_sq = combined_radius * combined_radius
        if dist_sq > r_sq:
            w = rel_v - inv_tau * rel_p
            w_len_sq = float(np.dot(w, w))
            dot_p = float(np.dot(w, rel_p))
            if dot_p < 0.0 and dot_p * dot_p > r_sq * w_len_sq:
                w_len = math.sqrt(max(w_len_sq, 1e-12))
                unit_w = w / w_len
                line_dir = np.array([unit_w[1], -unit_w[0]], dtype=np.float64)
                u = (combined_radius * inv_tau - w_len) * unit_w
            else:
                leg = math.sqrt(max(dist_sq - r_sq, 1e-12))
                if _det2(rel_p, w) > 0.0:
                    line_dir = np.array([rel_p[0] * leg - rel_p[1] * combined_radius,
                                         rel_p[0] * combined_radius + rel_p[1] * leg], dtype=np.float64) / dist_sq
                else:
                    line_dir = -np.array([rel_p[0] * leg + rel_p[1] * combined_radius,
                                          -rel_p[0] * combined_radius + rel_p[1] * leg], dtype=np.float64) / dist_sq
                u = float(np.dot(rel_v, line_dir)) * line_dir - rel_v
        else:
            w = rel_v - inv_step * rel_p
            w_len = float(np.linalg.norm(w))
            n_hat = (-rel_p / max(math.sqrt(dist_sq), 1e-6)) if w_len < 1e-6 else (w / w_len)
            line_dir = np.array([n_hat[1], -n_hat[0]], dtype=np.float64)
            u = (combined_radius * inv_step - w_len) * n_hat
        lines.append((v_i + 0.5 * u, line_dir))

    if not lines:
        return clip_norm(v_pref, v_max)
    line_fail, res = _lp2(lines, v_max, v_pref_biased, dir_opt=False)
    if line_fail < len(lines):
        res = _lp3(lines, line_fail, v_max, res)
    return clip_norm(res, v_max)


class SwarmKxKAssemblyNode(Node):
    def __init__(self) -> None:
        super().__init__("swarm_3x3_assembly")

        self.declare_parameter("grid_size", 3)
        self.declare_parameter("use_mocap", True)
        self.declare_parameter("goal_x", float("nan"))
        self.declare_parameter("goal_y", float("nan"))
        self.grid_size = int(self.get_parameter("grid_size").value)
        self.use_mocap = bool(self.get_parameter("use_mocap").value)
        self.param_gx = float(self.get_parameter("goal_x").value)
        self.param_gy = float(self.get_parameter("goal_y").value)

        self.n = self.grid_size * self.grid_size
        self.target_edges = 2 * self.grid_size * (self.grid_size - 1)
        self.grid_step = 0.606
        half_span = 0.5 * (self.grid_size - 1)
        self.base_lattice = np.array(
            [[(r - half_span) * self.grid_step, (c - half_span) * self.grid_step]
             for r in range(self.grid_size) for c in range(self.grid_size)],
            dtype=np.float64,
        )

        # 按阵列边长自适应收缩速率，保证角船向心速度不超速度预算
        self.s_fast = min(0.65, 0.54 * 2.0 / max(1, self.grid_size - 1))
        self.s_fine = min(0.50, 0.42 * 2.0 / max(1, self.grid_size - 1))

        self.mass = 12.0
        self.izz = 0.90
        self.drag_lin = 10.0
        self.drag_quad = 8.0
        self.drag_w_lin = 5.5
        self.drag_w_quad = 4.0

        self.v_max = 1.35
        self.a_max = 1.95
        self.ac_max = 1.25
        self.as_max = 1.10

        self.scale = 3.80
        self.s_dot = 0.0
        self.lattice_center = np.zeros(2, dtype=np.float64)
        self.lattice_vel = np.zeros(2, dtype=np.float64)
        self.goal_center = np.zeros(2, dtype=np.float64)
        self.grid_theta = 0.0

        self.phase = "FUNNEL_ASSEMBLY"
        self.assignment: list[int] | None = None
        self.target_yaws: list[float] = [0.0] * self.n
        self.bottleneck_time_lb = 0.0
        self.start_time: float | None = None
        self.replan_tick = 0
        self.pending_assign: list[int] | None = None
        self.pending_streak = 0
        self.last_swap_time = -10.0
        self.swap_count = 0

        self.states: dict[int, tuple[np.ndarray, float, np.ndarray, float]] = {}
        self.thr_pubs: dict[tuple[int, str], any] = {}
        self.docked_edges = 0
        self.log_tick = 0

        odom_prefix = "/mocap/swarm" if self.use_mocap else "/swarm"
        odom_suffix = "odom" if self.use_mocap else "gt_odom"
        for i in range(self.n):
            self.create_subscription(
                Odometry, f"{odom_prefix}/usv_{i}/{odom_suffix}",
                lambda msg, idx=i: self._odom_cb(idx, msg), 10,
            )
            for tag in ("left", "right", "front", "rear"):
                self.thr_pubs[(i, tag)] = self.create_publisher(Float64, f"/swarm/usv_{i}/thruster_{tag}", 10)

        self.create_subscription(Int32, "/swarm/docked_edges", self._edges_cb, 10)
        self.pub_goal = self.create_publisher(PoseStamped, "/swarm/target_pose", 10)
        self.pub_lattice = self.create_publisher(PoseStamped, "/swarm/moving_lattice", 10)
        self.pub_viz_markers = self.create_publisher(MarkerArray, "/viz/swarm_markers", 10)
        self.pub_viz_centroid_path = self.create_publisher(NavPath, "/viz/swarm_centroid_path", 10)
        self.pub_viz_boat_targets = {
            i: self.create_publisher(PoseStamped, f"/viz/usv_{i}/target_pose", 10) for i in range(self.n)
        }
        self.centroid_path_poses: list[PoseStamped] = []

        self.dt = 0.05
        self.create_timer(self.dt, self.control_loop)
        src_name = "MoCap" if self.use_mocap else "GroundTruth"
        self.get_logger().info(
            f"{self.grid_size}x{self.grid_size} ({self.n} USVs) Forward-Funnel Planner started | Pose: {src_name}"
        )

    def _odom_cb(self, idx: int, msg: Odometry) -> None:
        p, v, w = msg.pose.pose.position, msg.twist.twist.linear, msg.twist.twist.angular
        pos = np.array([p.x, p.y], dtype=np.float64)
        yaw = quat_to_yaw(msg.pose.pose.orientation)
        if self.use_mocap:
            vel = np.array([v.x, v.y], dtype=np.float64)
        else:
            c, s = math.cos(yaw), math.sin(yaw)
            vel = np.array([c * v.x - s * v.y, s * v.x + c * v.y], dtype=np.float64)
        self.states[idx] = (pos, yaw, vel, float(w.z))

    def _edges_cb(self, msg: Int32) -> None:
        self.docked_edges = int(msg.data)

    def _publish_boat_wrench(self, idx: int, fx_b: float, fy_b: float, tau_z: float) -> None:
        arm_div = 4.0 * 0.18
        limit = 55.0
        vals = (
            ("left", 0.5 * fx_b - tau_z / arm_div),
            ("right", 0.5 * fx_b + tau_z / arm_div),
            ("front", 0.5 * fy_b + tau_z / arm_div),
            ("rear", 0.5 * fy_b - tau_z / arm_div),
        )
        for tag, val in vals:
            m = Float64()
            m.data = float(max(-limit, min(limit, val)))
            self.thr_pubs[(idx, tag)].publish(m)

    def _rotated_offsets(self, scale: float, theta: float | None = None) -> np.ndarray:
        th = self.grid_theta if theta is None else theta
        c, s = math.cos(th), math.sin(th)
        return (self.base_lattice * scale) @ np.array([[c, -s], [s, c]], dtype=np.float64).T

    def _sample_random_goal(self, init_centroid: np.ndarray) -> np.ndarray:
        if not math.isnan(self.param_gx) and not math.isnan(self.param_gy):
            return np.clip(np.array([self.param_gx, self.param_gy], dtype=np.float64), -8.2, 8.2)
        best_pt = np.clip(-init_centroid, -7.2, 7.2)
        best_d = 0.0
        for _ in range(120):
            pt = np.array([random.uniform(-7.8, 7.8), random.uniform(-7.8, 7.8)], dtype=np.float64)
            d = float(np.linalg.norm(pt - init_centroid))
            if d >= 7.5:
                return pt
            if d > best_d:
                best_d, best_pt = d, pt
        return best_pt

    def _build_kinodynamic_time_matrix(self, positions: np.ndarray, velocities: np.ndarray, targets: np.ndarray) -> np.ndarray:
        t_mat = np.zeros((self.n, self.n), dtype=np.float64)
        for i in range(self.n):
            for s in range(self.n):
                t_mat[i, s] = kinodynamic_min_time(positions[i], velocities[i], targets[s], self.v_max, self.a_max)
        return t_mat

    def _plan_initial_mission(self) -> None:
        positions = np.array([self.states[i][0] for i in range(self.n)], dtype=np.float64)
        velocities = np.array([self.states[i][2] for i in range(self.n)], dtype=np.float64)
        yaws = [self.states[i][1] for i in range(self.n)]
        init_centroid = np.mean(positions, axis=0)

        self.goal_center = self._sample_random_goal(init_centroid)
        d_cg = float(np.linalg.norm(self.goal_center - init_centroid))
        self.lattice_center = init_centroid.copy()
        self.lattice_vel = np.zeros(2, dtype=np.float64)

        best_key = (float("inf"), float("inf"))
        best_theta, best_assign, best_tstar = 0.0, list(range(self.n)), 0.0
        for k in range(18):
            theta = k * (0.5 * math.pi / 18.0)
            goal_slots = self.goal_center[None, :] + self._rotated_offsets(1.0, theta=theta)
            t_mat = self._build_kinodynamic_time_matrix(positions, velocities, goal_slots)
            t_star, assign = solve_minimax_assignment(t_mat)
            key = (round(t_star, 3), sum(float(t_mat[i, assign[i]]) ** 2 for i in range(self.n)))
            if key < best_key:
                best_key, best_theta, best_assign, best_tstar = key, theta, assign, t_star

        self.grid_theta = best_theta
        self.assignment = best_assign
        self.bottleneck_time_lb = best_tstar
        self.target_yaws = [nearest_quarter_turn(yaws[i], self.grid_theta) for i in range(self.n)]

        offsets_unit = self._rotated_offsets(1.0)
        num = sum(float(np.dot(positions[i] - init_centroid, offsets_unit[self.assignment[i]])) for i in range(self.n))
        den = sum(float(np.dot(offsets_unit[self.assignment[i]], offsets_unit[self.assignment[i]])) for i in range(self.n))
        self.scale = max(1.8, min(4.6, num / max(den, 1e-6)))
        self.s_dot = 0.0
        self.start_time = self.get_clock().now().nanoseconds * 1e-9

        self.get_logger().info(
            f"=== {self.grid_size}x{self.grid_size} Forward-Funnel Mission ===\n"
            f"  Centroid=({init_centroid[0]:.2f},{init_centroid[1]:.2f}) -> "
            f"Goal=({self.goal_center[0]:.2f},{self.goal_center[1]:.2f}) [dist={d_cg:.2f}m]\n"
            f"  s0={self.scale:.2f}x | theta={math.degrees(self.grid_theta):.1f} deg | T_LB={best_tstar:.2f}s"
        )

    def _try_online_reassignment(
        self, now_sec: float, positions: np.ndarray, velocities: np.ndarray, yaws: list[float], cur_targets: np.ndarray
    ) -> None:
        if self.scale <= 1.25 or self.phase != "FUNNEL_ASSEMBLY" or (now_sec - self.last_swap_time < 0.80):
            return
        t_mat = self._build_kinodynamic_time_matrix(positions, velocities, cur_targets)
        t_star_new, assign_new = solve_minimax_assignment(t_mat)
        if assign_new == self.assignment:
            self.pending_assign, self.pending_streak = None, 0
            return
        cur_times = [float(t_mat[i, self.assignment[i]]) for i in range(self.n)]
        new_times = [float(t_mat[i, assign_new[i]]) for i in range(self.n)]
        t_star_cur = max(cur_times)
        if (t_star_new < 0.90 * t_star_cur - 0.08) or (
            t_star_new <= t_star_cur + 0.05 and sum(t * t for t in new_times) < 0.85 * sum(t * t for t in cur_times)
        ):
            if assign_new == self.pending_assign:
                self.pending_streak += 1
            else:
                self.pending_assign, self.pending_streak = assign_new, 1
            if self.pending_streak >= 2:
                self.assignment = assign_new
                self.target_yaws = [nearest_quarter_turn(yaws[i], self.grid_theta) for i in range(self.n)]
                self.last_swap_time = now_sec
                self.pending_assign, self.pending_streak = None, 0
                self.swap_count += 1
                self.get_logger().info(f"[Online Replan #{self.swap_count}] Swap: {t_star_cur:.2f}s -> {t_star_new:.2f}s")
        else:
            self.pending_assign, self.pending_streak = None, 0

    def _publish_viz_topics(
        self, positions: np.ndarray, yaws: list[float], targets: np.ndarray, swarm_centroid: np.ndarray
    ) -> None:
        stamp = self.get_clock().now().to_msg()
        qx, qy, qz, qw = yaw_to_quat(self.grid_theta)
        gmsg = PoseStamped()
        gmsg.header.stamp, gmsg.header.frame_id = stamp, "world"
        gmsg.pose.position.x, gmsg.pose.position.y = float(self.goal_center[0]), float(self.goal_center[1])
        gmsg.pose.orientation.x, gmsg.pose.orientation.y, gmsg.pose.orientation.z, gmsg.pose.orientation.w = qx, qy, qz, qw
        self.pub_goal.publish(gmsg)

        lmsg = PoseStamped()
        lmsg.header = gmsg.header
        lmsg.pose.position.x, lmsg.pose.position.y, lmsg.pose.position.z = (
            float(self.lattice_center[0]), float(self.lattice_center[1]), float(self.scale)
        )
        lmsg.pose.orientation = gmsg.pose.orientation
        self.pub_lattice.publish(lmsg)

        # 单船目标位姿（便于在 Foxglove Plot 中对比 /mocap/swarm/usv_i/pose 与 /viz/usv_i/target_pose）
        for i in range(self.n):
            s = self.assignment[i]
            tmsg = PoseStamped()
            tmsg.header.stamp, tmsg.header.frame_id = stamp, "world"
            tmsg.pose.position.x, tmsg.pose.position.y, tmsg.pose.position.z = float(targets[s, 0]), float(targets[s, 1]), 0.02
            bqx, bqy, bqz, bqw = yaw_to_quat(self.target_yaws[i])
            tmsg.pose.orientation.x, tmsg.pose.orientation.y, tmsg.pose.orientation.z, tmsg.pose.orientation.w = bqx, bqy, bqz, bqw
            self.pub_viz_boat_targets[i].publish(tmsg)

        # 集群质心轨迹 Path
        if self.log_tick % 4 == 0:
            c_ps = PoseStamped()
            c_ps.header.stamp, c_ps.header.frame_id = stamp, "world"
            c_ps.pose.position.x, c_ps.pose.position.y, c_ps.pose.position.z = float(swarm_centroid[0]), float(swarm_centroid[1]), 0.05
            c_ps.pose.orientation.w = 1.0
            self.centroid_path_poses.append(c_ps)
            if len(self.centroid_path_poses) > 400:
                self.centroid_path_poses.pop(0)
            cp = NavPath()
            cp.header.stamp, cp.header.frame_id = stamp, "world"
            cp.poses = list(self.centroid_path_poses)
            self.pub_viz_centroid_path.publish(cp)

        # Foxglove 3D MarkerArray：船体位置、目标槽位、连线与最终目标框
        ma = MarkerArray()
        line_pts: list[Point] = []
        for i in range(self.n):
            s = self.assignment[i]
            m_boat = Marker()
            m_boat.header.stamp, m_boat.header.frame_id = stamp, "world"
            m_boat.ns, m_boat.id, m_boat.type, m_boat.action = "usv_pose", i, Marker.CUBE, Marker.ADD
            m_boat.pose.position.x, m_boat.pose.position.y, m_boat.pose.position.z = float(positions[i, 0]), float(positions[i, 1]), 0.05
            bqx, bqy, bqz, bqw = yaw_to_quat(yaws[i])
            m_boat.pose.orientation.x, m_boat.pose.orientation.y, m_boat.pose.orientation.z, m_boat.pose.orientation.w = bqx, bqy, bqz, bqw
            m_boat.scale.x, m_boat.scale.y, m_boat.scale.z = 0.60, 0.60, 0.14
            m_boat.color.r, m_boat.color.g, m_boat.color.b, m_boat.color.a = 0.20, 0.62, 0.95, 0.78
            ma.markers.append(m_boat)

            m_tgt = Marker()
            m_tgt.header.stamp, m_tgt.header.frame_id = stamp, "world"
            m_tgt.ns, m_tgt.id, m_tgt.type, m_tgt.action = "usv_target", i, Marker.CYLINDER, Marker.ADD
            m_tgt.pose.position.x, m_tgt.pose.position.y, m_tgt.pose.position.z = float(targets[s, 0]), float(targets[s, 1]), 0.02
            m_tgt.pose.orientation.w = 1.0
            m_tgt.scale.x, m_tgt.scale.y, m_tgt.scale.z = 0.22, 0.22, 0.04
            m_tgt.color.r, m_tgt.color.g, m_tgt.color.b, m_tgt.color.a = 1.0, 0.80, 0.10, 0.85
            ma.markers.append(m_tgt)

            line_pts.append(Point(x=float(positions[i, 0]), y=float(positions[i, 1]), z=0.10))
            line_pts.append(Point(x=float(targets[s, 0]), y=float(targets[s, 1]), z=0.10))

        m_lines = Marker()
        m_lines.header.stamp, m_lines.header.frame_id = stamp, "world"
        m_lines.ns, m_lines.id, m_lines.type, m_lines.action = "assign_lines", 0, Marker.LINE_LIST, Marker.ADD
        m_lines.scale.x = 0.03
        m_lines.color.r, m_lines.color.g, m_lines.color.b, m_lines.color.a = 1.0, 0.85, 0.20, 0.75
        m_lines.points = line_pts
        ma.markers.append(m_lines)

        m_goal = Marker()
        m_goal.header.stamp, m_goal.header.frame_id = stamp, "world"
        m_goal.ns, m_goal.id, m_goal.type, m_goal.action = "goal_box", 0, Marker.LINE_STRIP, Marker.ADD
        m_goal.scale.x = 0.05
        m_goal.color.r, m_goal.color.g, m_goal.color.b, m_goal.color.a = 0.10, 0.95, 0.35, 0.95
        c_g, s_g = math.cos(self.grid_theta), math.sin(self.grid_theta)
        half_g = 0.5 * self.grid_size * self.grid_step
        for lx, ly in [(-half_g, -half_g), (half_g, -half_g), (half_g, half_g), (-half_g, half_g), (-half_g, -half_g)]:
            m_goal.points.append(Point(
                x=float(self.goal_center[0] + c_g * lx - s_g * ly),
                y=float(self.goal_center[1] + s_g * lx + c_g * ly),
                z=0.06,
            ))
        ma.markers.append(m_goal)
        self.pub_viz_markers.publish(ma)

    def control_loop(self) -> None:
        if len(self.states) < self.n:
            return
        if self.assignment is None:
            self._plan_initial_mission()

        now_sec = self.get_clock().now().nanoseconds * 1e-9
        positions = np.array([self.states[i][0] for i in range(self.n)], dtype=np.float64)
        velocities = np.array([self.states[i][2] for i in range(self.n)], dtype=np.float64)
        yaws = [self.states[i][1] for i in range(self.n)]
        wzs = [self.states[i][3] for i in range(self.n)]

        offsets_unit = self._rotated_offsets(1.0)
        targets = self.lattice_center[None, :] + offsets_unit * self.scale

        self.replan_tick += 1
        if self.replan_tick % 5 == 0:
            self._try_online_reassignment(now_sec, positions, velocities, yaws, targets)

        pos_errs = [float(np.linalg.norm(positions[i] - targets[self.assignment[i]])) for i in range(self.n)]
        yaw_errs = [abs(wrap_angle(self.target_yaws[i] - yaws[i])) for i in range(self.n)]
        max_pos_err, max_yaw_err = max(pos_errs), max(yaw_errs)

        swarm_centroid = np.mean(positions, axis=0)
        swarm_vel = np.mean(velocities, axis=0)
        swarm_speed = float(np.linalg.norm(swarm_vel))
        to_goal_from_swarm = self.goal_center - swarm_centroid
        dist_swarm_goal = float(np.linalg.norm(to_goal_from_swarm))
        dir_g = (to_goal_from_swarm / dist_swarm_goal) if dist_swarm_goal > 1e-3 else np.zeros(2)

        v_c_des = np.zeros(2, dtype=np.float64)
        s_dot_des = 0.0

        if self.phase == "FUNNEL_ASSEMBLY":
            v_brake_goal = math.sqrt(2.0 * self.ac_max * dist_swarm_goal)
            v_cruise = min(max(0.58, 0.82 * math.exp(-0.8 * max(0.0, max_pos_err - 0.50))), v_brake_goal)
            desired_center = swarm_centroid + min(0.35, dist_swarm_goal) * dir_g
            v_c_des = clip_norm(
                v_cruise * dir_g + 1.2 * (desired_center - self.lattice_center),
                min(0.88, v_brake_goal + 0.15),
            )

            rem_s = max(0.0, self.scale - 1.0)
            s_brake = math.sqrt(2.0 * self.as_max * rem_s)
            if self.scale > 1.65:
                s_gate = math.exp(-0.7 * max(0.0, max_pos_err - 0.65))
                s_dot_des = -min(self.s_fast * s_gate, s_brake)
            else:
                s_gate = math.exp(-2.0 * max(0.0, max_pos_err - 0.22)) * math.exp(-1.8 * max(0.0, max_yaw_err - 0.20))
                s_dot_des = -min(self.s_fine * s_gate, s_brake)

            if self.scale <= 1.003 and self.docked_edges >= self.target_edges and max_pos_err < 0.14:
                self.phase = "RIGID_TRANSIT"
                elapsed_dock = now_sec - (self.start_time or now_sec)
                self.get_logger().info(
                    f"=== {self.target_edges}/{self.target_edges} LOCKED MID-FLIGHT at t={elapsed_dock:.1f}s | "
                    f"v_swarm={swarm_speed:.2f}m/s | remaining_to_goal={dist_swarm_goal:.2f}m ==="
                )

        elif self.phase == "RIGID_TRANSIT":
            self.scale, self.s_dot = 1.0, 0.0
            to_goal_lat = self.goal_center - self.lattice_center
            dist_lat = float(np.linalg.norm(to_goal_lat))
            if dist_lat > 0.02:
                v_c_des = min(1.22, math.sqrt(2.0 * self.ac_max * dist_lat)) * (to_goal_lat / dist_lat)
            if dist_swarm_goal < 0.10 and swarm_speed < 0.14 and self.docked_edges >= self.target_edges:
                self.phase = "ARRIVED_LOCKED"
                elapsed = now_sec - (self.start_time or now_sec)
                self.get_logger().info(
                    f"=== {self.grid_size}x{self.grid_size} ARRIVED & LOCKED in {elapsed:.1f}s "
                    f"(T_LB={self.bottleneck_time_lb:.1f}s, swaps={self.swap_count})! ==="
                )

        a_c = clip_norm((v_c_des - self.lattice_vel) / self.dt, self.ac_max)
        self.lattice_vel = clip_norm(self.lattice_vel + a_c * self.dt, 1.22)
        self.lattice_center = self.lattice_center + self.lattice_vel * self.dt

        s_ddot = max(-self.as_max, min(self.as_max, (s_dot_des - self.s_dot) / self.dt))
        next_scale = max(1.0, self.scale + (self.s_dot + s_ddot * self.dt) * self.dt)
        self.s_dot = (next_scale - self.scale) / self.dt
        self.scale = next_scale

        targets = self.lattice_center[None, :] + offsets_unit * self.scale
        self._publish_viz_topics(positions, yaws, targets, swarm_centroid)

        if self.phase == "FUNNEL_ASSEMBLY" and self.scale > 1.12:
            orca_r = min(1.02, 0.78 * self.grid_step * self.scale)
            orca_tau = 1.4 if self.scale > 1.7 else 0.9
        else:
            orca_r, orca_tau = 0.0, 1.0

        f_common = np.zeros(2, dtype=np.float64)
        if self.phase in ("RIGID_TRANSIT", "ARRIVED_LOCKED"):
            err_c = self.goal_center - swarm_centroid
            dc = float(np.linalg.norm(err_c))
            v_des_c = (min(1.22, math.sqrt(2.0 * self.ac_max * dc)) * (err_c / dc)) if dc > 1e-3 else np.zeros(2)
            a_common = clip_norm(a_c + 2.2 * (v_des_c - swarm_vel) + 1.1 * err_c, self.a_max)
            v_ref_c = v_des_c if self.phase == "RIGID_TRANSIT" else np.zeros(2)
            f_common = self.mass * a_common + self.drag_lin * v_ref_c + self.drag_quad * float(np.linalg.norm(v_ref_c)) * v_ref_c
            if self.phase == "ARRIVED_LOCKED":
                f_common *= 0.28

        for i in range(self.n):
            s = self.assignment[i]
            pos, vel, yaw, wz = positions[i], velocities[i], yaws[i], wzs[i]
            goal = targets[s]
            if self.phase in ("RIGID_TRANSIT", "ARRIVED_LOCKED"):
                f_w = f_common + (4.0 if self.phase == "RIGID_TRANSIT" else 1.5) * (goal - pos)
                f_limit = 48.0 if self.phase == "RIGID_TRANSIT" else 12.0
            else:
                v_ff = self.lattice_vel + self.s_dot * offsets_unit[s]
                a_ff = a_c + s_ddot * offsets_unit[s]
                v_pref = clip_norm(v_ff + 1.85 * (goal - pos), self.v_max)
                v_safe = compute_orca_velocity(i, positions, velocities, v_pref, self.v_max, orca_r, orca_tau)
                a_cmd = clip_norm(a_ff + 2.40 * (v_safe - vel), self.a_max)
                v_spd = float(np.linalg.norm(v_safe))
                f_w = self.mass * a_cmd + self.drag_lin * v_safe + self.drag_quad * v_spd * v_safe
                if self.scale <= 1.08:
                    inward = self.lattice_center - pos
                    in_d = float(np.linalg.norm(inward))
                    if in_d > 0.05:
                        f_w += 3.8 * (inward / in_d)
                f_limit = 48.0

            f_w = clip_norm(f_w, f_limit)
            err_yaw = wrap_angle(self.target_yaws[i] - yaw)
            alpha_cmd = max(-7.5, min(7.5, 9.5 * err_yaw - 4.2 * wz))
            tau_z = self.izz * alpha_cmd + self.drag_w_lin * wz + self.drag_w_quad * abs(wz) * wz
            if self.phase == "ARRIVED_LOCKED":
                tau_z *= 0.25
            tau_z = max(-9.0, min(9.0, tau_z))

            c, s_ang = math.cos(yaw), math.sin(yaw)
            self._publish_boat_wrench(i, float(c * f_w[0] + s_ang * f_w[1]), float(-s_ang * f_w[0] + c * f_w[1]), tau_z)

        self.log_tick += 1
        if self.log_tick % 30 == 0:
            self.get_logger().info(
                f"[{self.grid_size}x{self.grid_size} {self.phase}] s={self.scale:.2f}x | v={swarm_speed:.2f}m/s | "
                f"goal_d={dist_swarm_goal:.2f}m | max_err={max_pos_err*100:.1f}cm | "
                f"edges={self.docked_edges}/{self.target_edges}"
            )


def main() -> None:
    rclpy.init()
    node = SwarmKxKAssemblyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()