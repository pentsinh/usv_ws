#!/usr/bin/env python3
"""
通用 K x K (2x2 / 3x3 / 4x4) 磁吸无人船集群 24m 场景 SDF 生成脚本 (generate_swarm_3x3_world.py)

在 24m 稳健基线基础上：
  1. 船体视觉替换为减面轻量模型 Boat_FloatForm_v9_light.STL（等比缩放至 0.60m 船宽，保留原始 0.60m 物理碰撞、磁铁坐标与控制参数）；
  2. 4 根角柱将 ArUco DICT_4X4_50（0.46m）垫高至 z=0.198m，完全避开船顶突起（z_max=0.189m）；
  3. 全局禁用阴影（<shadows>false</shadows> + 全模型 <cast_shadows>false</cast_shadows>）并将顶视相机降至 10 Hz，加速 WSL2 llvmpipe 渲染。

用法：
python3 generate_swarm_3x3_world.py --grid 2   # 生成 4 艘船 (2x2)
python3 generate_swarm_3x3_world.py --grid 3   # 生成 9 艘船 (3x3，默认)
python3 generate_swarm_3x3_world.py --grid 4   # 生成 16 艘船 (4x4)
"""

import argparse
import math
import random
from pathlib import Path
import xml.etree.ElementTree as ET

# 标准 OpenCV ArUco DICT_4X4_50 ID=0..15 矩阵
ARUCO_MATRICES = {
    0: ["######", "#.#..#", "##.#.#", "###..#", "###.##", "######"],
    1: ["######", "######", "#....#", "#.##.#", "#.#.##", "######"],
    2: ["######", "###..#", "###..#", "###.##", "#..#.#", "######"],
    3: ["######", "#.##.#", "#.##.#", "##.###", "##..##", "######"],
    4: ["######", "##.#.#", "##.###", "#.##.#", "#...##", "######"],
    5: ["######", "##...#", "#.##.#", "#..###", "#..#.#", "######"],
    6: ["######", "#.##.#", "#...##", "###.##", "#...##", "######"],
    7: ["######", "#..###", "##.###", "#....#", "###.##", "######"],
    8: ["######", "#....#", "#...##", "#..#.#", "#.#.##", "######"],
    9: ["######", "#..###", "#....#", "##.#.#", "##..##", "######"],
    10: ["######", "#....#", "#.##.#", "#.##.#", "####.#", "######"],
    11: ["######", "####.#", "####.#", "#.#.##", "##...#", "######"],
    12: ["######", "######", "#...##", "#.#..#", "##...#", "######"],
    13: ["######", "###.##", "#.#.##", "######", "#....#", "######"],
    14: ["######", "###.##", "##.###", "#.#..#", "####.#", "######"],
    15: ["######", "###.##", "##..##", "###..#", "#...##", "######"],
}

BOAT_COLORS = [
    "0.86 0.42 0.10", "0.20 0.52 0.80", "0.20 0.68 0.42", "0.78 0.28 0.52",
    "0.85 0.68 0.14", "0.46 0.34 0.78", "0.16 0.68 0.72", "0.78 0.30 0.24",
    "0.52 0.66 0.22", "0.90 0.52 0.32", "0.30 0.64 0.88", "0.34 0.76 0.54",
    "0.84 0.42 0.68", "0.74 0.58 0.20", "0.56 0.46 0.86", "0.24 0.74 0.76",
]


def sample_random_poses(grid_size: int = 3) -> list[tuple[float, float, float]]:
    n = grid_size * grid_size
    cx = random.choice([-1.0, 1.0]) * random.uniform(3.2, 4.6)
    cy = random.choice([-1.0, 1.0]) * random.uniform(3.2, 4.6)
    spread = 2.6 if grid_size == 2 else (3.6 if grid_size == 3 else 4.6)
    min_dist = 1.65 if grid_size <= 3 else 1.50
    poses: list[tuple[float, float, float]] = []
    attempts = 0
    while len(poses) < n and attempts < 20000:
        attempts += 1
        x = max(-8.6, min(8.6, cx + random.uniform(-spread, spread)))
        y = max(-8.6, min(8.6, cy + random.uniform(-spread, spread)))
        if all(math.hypot(x - px, y - py) >= min_dist for px, py, _ in poses):
            yaw = random.uniform(-math.pi, math.pi)
            poses.append((x, y, yaw))
    if len(poses) < n:
        raise RuntimeError(f"Failed to sample {n} non-overlapping random poses.")
    return poses


def make_aruco_visuals(prefix: str, marker_id: int, z_base: float = 0.198, grid_size: float = 0.46) -> str:
    mat = ARUCO_MATRICES[marker_id]
    cell = grid_size / 6.0
    quiet = grid_size + 0.08
    # 4 根角柱支撑起 ArUco 顶板，避开 Boat_FloatForm_v9 船顶中央突起 (z_max = 0.189m)
    post_h = z_base - 0.070
    post_z = 0.070 + 0.5 * post_h
    lines = []
    for pidx, (px, py) in enumerate([(0.23, 0.23), (0.23, -0.23), (-0.23, -0.23), (-0.23, 0.23)]):
        lines.append(
            f'''        <visual name="{prefix}_post_{pidx}">
        <cast_shadows>false</cast_shadows>
        <pose>{px:.3f} {py:.3f} {post_z:.4f} 0 0 0</pose>
        <geometry><cylinder><radius>0.010</radius><length>{post_h:.4f}</length></cylinder></geometry>
        <material><ambient>0.25 0.27 0.30 1</ambient><diffuse>0.25 0.27 0.30 1</diffuse></material>
        </visual>'''
        )

    lines.append(
        f'''        <visual name="{prefix}_marker_bg">
        <cast_shadows>false</cast_shadows>
        <pose>0 0 {z_base:.4f} 0 0 0</pose>
        <geometry><box><size>{quiet:.4f} {quiet:.4f} 0.004</size></box></geometry>
        <material><ambient>0.96 0.96 0.96 1</ambient><diffuse>0.96 0.96 0.96 1</diffuse></material>
        </visual>'''
    )
    z_tile = z_base + 0.003
    idx = 0
    for r in range(6):
        for c in range(6):
            if mat[r][c] == "#":
                x = (2.5 - r) * cell
                y = (2.5 - c) * cell
                lines.append(
                    f'''        <visual name="{prefix}_m{marker_id}_{idx}">
        <cast_shadows>false</cast_shadows>
        <pose>{x:.4f} {y:.4f} {z_tile:.4f} 0 0 0</pose>
        <geometry><box><size>{cell + 0.0005:.4f} {cell + 0.0005:.4f} 0.002</size></box></geometry>
        <material><ambient>0.02 0.02 0.02 1</ambient><diffuse>0.02 0.02 0.02 1</diffuse></material>
        </visual>'''
                )
                idx += 1
    return "\n".join(lines)


def make_magnet_visuals(prefix: str) -> str:
    magnets = [
        ("px_l",  0.302,  0.16, 0.01, 0.012, 0.06, 0.045),
        ("px_r",  0.302, -0.16, 0.01, 0.012, 0.06, 0.045),
        ("nx_l", -0.302,  0.16, 0.01, 0.012, 0.06, 0.045),
        ("nx_r", -0.302, -0.16, 0.01, 0.012, 0.06, 0.045),
        ("py_f",  0.16,  0.302, 0.01, 0.06, 0.012, 0.045),
        ("py_b", -0.16,  0.302, 0.01, 0.06, 0.012, 0.045),
        ("ny_f",  0.16, -0.302, 0.01, 0.06, 0.012, 0.045),
        ("ny_b", -0.16, -0.302, 0.01, 0.06, 0.012, 0.045),
    ]
    return "\n".join(
        f'''        <visual name="{prefix}_mag_{tag}">
        <cast_shadows>false</cast_shadows>
        <pose>{mx:.3f} {my:.3f} {mz:.3f} 0 0 0</pose>
        <geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>
        <material><ambient>0.80 0.12 0.14 1</ambient><diffuse>0.80 0.12 0.14 1</diffuse></material>
        </visual>'''
        for tag, mx, my, mz, sx, sy, sz in magnets
    )


def make_lightweight_usv(idx: int, x: float, y: float, yaw: float, stl_uri: str) -> str:
    model_name = f"usv_{idx}"
    prefix = f"u{idx}"
    rgb = BOAT_COLORS[idx % len(BOAT_COLORS)]

    offsets = [(-0.15, -0.15, "bl"), (-0.15, 0.15, "br"), (0.15, -0.15, "fl"), (0.15, 0.15, "fr")]
    cols_xml = "\n".join(
        f'''        <collision name="{prefix}_col_{tag}">
        <pose>{dx:.3f} {dy:.3f} 0 0 0 0</pose>
        <geometry><box><size>0.30 0.30 0.14</size></box></geometry>
        <surface>
            <friction><ode><mu>0.25</mu><mu2>0.25</mu2></ode></friction>
            <bounce><restitution_coefficient>0.02</restitution_coefficient></bounce>
        </surface>
        </collision>'''
        for dx, dy, tag in offsets
    )

    marker_xml = make_aruco_visuals(prefix, marker_id=idx, z_base=0.198, grid_size=0.46)
    magnets_xml = make_magnet_visuals(prefix)

    specs = [
        ("left",   0.0,   0.18, "1 0 0", "0 1.5708 0"),
        ("right",  0.0,  -0.18, "1 0 0", "0 1.5708 0"),
        ("front",  0.18,  0.0,  "0 1 0", "1.5708 0 0"),
        ("rear",  -0.18,  0.0,  "0 1 0", "1.5708 0 0"),
    ]
    thr_blocks = []
    thr_plugins = []
    for tag, tx, ty, axis, vis_rpy in specs:
        lname = f"{prefix}_thr_{tag}_link"
        jname = f"{prefix}_thr_{tag}_joint"
        thr_blocks.append(
            f'''      <link name="{lname}">
        <pose>{tx:.3f} {ty:.3f} -0.090 0 0 0</pose>
        <inertial>
        <mass>0.08</mass>
        <inertia><ixx>0.0002</ixx><iyy>0.0002</iyy><izz>0.0002</izz></inertia>
        </inertial>
        <visual name="{lname}_vis">
        <cast_shadows>false</cast_shadows>
        <pose>0 0 0 {vis_rpy}</pose>
        <geometry><cylinder><radius>0.026</radius><length>0.06</length></cylinder></geometry>
        <material><ambient>0.12 0.12 0.14 1</ambient><diffuse>0.12 0.12 0.14 1</diffuse></material>
        </visual>
    </link>
    <joint name="{jname}" type="revolute">
        <parent>base_link</parent>
        <child>{lname}</child>
        <axis>
        <xyz>{axis}</xyz>
        <limit><lower>-1e16</lower><upper>1e16</upper></limit>
        </axis>
    </joint>'''
        )
        thr_plugins.append(
            f'''      <plugin filename="gz-sim-thruster-system"
            name="gz::sim::systems::Thruster">
        <namespace>swarm</namespace>
        <joint_name>{jname}</joint_name>
        <topic>{model_name}/thruster_{tag}</topic>
        <use_angvel_cmd>false</use_angvel_cmd>
        <velocity_control>true</velocity_control>
        <fluid_density>1000</fluid_density>
        <propeller_diameter>0.08</propeller_diameter>
    </plugin>'''
        )

    return f'''    <model name="{model_name}">
    <pose>{x:.3f} {y:.3f} 0.02 0 0 {yaw:.4f}</pose>
    <link name="base_link">
        <inertial>
        <pose>0 0 -0.18 0 0 0</pose>
        <mass>12.0</mass>
        <inertia>
            <ixx>0.80</ixx><iyy>0.80</iyy><izz>0.90</izz>
            <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz>
        </inertia>
        </inertial>
{cols_xml}
        <visual name="{prefix}_hull_vis">
        <cast_shadows>false</cast_shadows>
        <pose>-0.30352 0.33358 -0.28834 1.5707963 0 0</pose>
        <geometry>
            <mesh>
            <uri>{stl_uri}</uri>
            <scale>0.0026132 0.0026132 0.0026132</scale>
            </mesh>
        </geometry>
        <material><ambient>{rgb} 1</ambient><diffuse>{rgb} 1</diffuse></material>
        </visual>
{magnets_xml}
{marker_xml}
    </link>
{chr(10).join(thr_blocks)}
    <plugin filename="gz-sim-hydrodynamics-system"
            name="gz::sim::systems::Hydrodynamics">
        <link_name>base_link</link_name>
        <xU>-10.0</xU><yV>-10.0</yV><zW>-40.0</zW>
        <kP>-22.0</kP><mQ>-22.0</mQ><nR>-5.5</nR>
        <xUabsU>-8.0</xUabsU><yVabsV>-8.0</yVabsV><zWabsW>-30.0</zWabsW>
        <kPabsP>-15.0</kPabsP><mQabsQ>-15.0</mQabsQ><nRabsR>-4.0</nRabsR>
    </plugin>
{chr(10).join(thr_plugins)}
    <plugin filename="gz-sim-odometry-publisher-system"
            name="gz::sim::systems::OdometryPublisher">
        <odom_frame>world</odom_frame>
        <robot_base_frame>{model_name}/base_link</robot_base_frame>
        <odom_topic>/swarm/{model_name}/gt_odom</odom_topic>
        <odom_publish_frequency>50</odom_publish_frequency>
        <dimensions>3</dimensions>
    </plugin>
    </model>'''


def make_room_walls(half_size: float = 12.0, z_min: float = -2.0, z_max: float = 11.2, thickness: float = 0.15) -> str:
    length = half_size * 2.0
    height = z_max - z_min
    z_center = 0.5 * (z_min + z_max)
    walls = [
        ("wall_north", half_size,  0.0,        thickness, length),
        ("wall_south", -half_size, 0.0,        thickness, length),
        ("wall_east",  0.0,        half_size,  length,    thickness),
        ("wall_west",  0.0,        -half_size, length,    thickness),
    ]
    links = "\n".join(
        f'''      <link name="{name}">
        <pose>{wx:.2f} {wy:.2f} {z_center:.2f} 0 0 0</pose>
        <collision name="{name}_col"><geometry><box><size>{sx:.2f} {sy:.2f} {height:.2f}</size></box></geometry></collision>
        <visual name="{name}_vis">
        <cast_shadows>false</cast_shadows>
        <geometry><box><size>{sx:.2f} {sy:.2f} {height:.2f}</size></box></geometry>
        <material><ambient>0.72 0.84 0.92 0.14</ambient><diffuse>0.72 0.84 0.92 0.14</diffuse></material>
        </visual>
    </link>'''
        for name, wx, wy, sx, sy in walls
    )
    return f'    <model name="pool_walls">\n      <static>true</static>\n{links}\n    </model>'


def build_sdf(grid_size: int = 3, stl_path: Path | None = None) -> str:
    if stl_path is None:
        base_dir = Path(__file__).resolve().parent
        light_stl = base_dir / "Boat_FloatForm_v9_light.STL"
        stl_path = light_stl if light_stl.exists() else (base_dir / "Boat_FloatForm_v9.STL")
    stl_uri = f"file://{stl_path}"

    poses = sample_random_poses(grid_size=grid_size)
    boats_xml = "\n\n".join(make_lightweight_usv(i, x, y, yaw, stl_uri) for i, (x, y, yaw) in enumerate(poses))
    walls_xml = make_room_walls()

    return f'''<?xml version="1.0" ?>
<sdf version="1.9">
<world name="swarm_3x3_world">
    <scene><ambient>0.65 0.65 0.65 1</ambient><shadows>false</shadows></scene>
    <physics name="4ms" type="ignored">
    <max_step_size>0.004</max_step_size>
    <real_time_factor>1.0</real_time_factor>
    </physics>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-apply-link-wrench-system" name="gz::sim::systems::ApplyLinkWrench"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
    <render_engine>ogre2</render_engine>
    </plugin>

    <plugin filename="gz-sim-buoyancy-system" name="gz::sim::systems::Buoyancy">
    <graded_buoyancy>
        <default_density>1000</default_density>
        <density_change>
        <above_depth>0</above_depth>
        <density>1</density>
        </density_change>
    </graded_buoyancy>
    </plugin>

    <light type="directional" name="sun">
    <cast_shadows>false</cast_shadows>
    <pose>0 0 22 0 0 0</pose>
    <diffuse>0.92 0.92 0.92 1</diffuse>
    <specular>0.2 0.2 0.2 1</specular>
    <direction>-0.2 0.1 -0.95</direction>
    </light>

    <model name="pool_floor">
    <static>true</static>
    <pose>0 0 -2.0 0 0 0</pose>
    <link name="floor_link">
        <collision name="floor_collision"><geometry><box><size>24 24 0.1</size></box></geometry></collision>
        <visual name="floor_visual">
        <cast_shadows>false</cast_shadows>
        <geometry><box><size>24 24 0.1</size></box></geometry>
        <material><ambient>0.15 0.25 0.35 1</ambient><diffuse>0.15 0.25 0.35 1</diffuse></material>
        </visual>
    </link>
    </model>

    <model name="water_surface">
    <static>true</static>
    <pose>0 0 0 0 0 0</pose>
    <link name="water_link">
        <visual name="water_visual">
        <cast_shadows>false</cast_shadows>
        <geometry><box><size>24 24 0.01</size></box></geometry>
        <material><ambient>0.05 0.45 0.75 0.42</ambient><diffuse>0.05 0.45 0.75 0.42</diffuse></material>
        </visual>
    </link>
    </model>

{walls_xml}

    <model name="mocap_camera_top">
    <static>true</static>
    <pose>0 0 10.5 0 1.5708 0</pose>
    <link name="camera_link">
        <visual name="camera_housing_vis">
        <cast_shadows>false</cast_shadows>
        <geometry><box><size>0.24 0.24 0.24</size></box></geometry>
        <material><ambient>0.12 0.12 0.14 1</ambient><diffuse>0.12 0.12 0.14 1</diffuse></material>
        </visual>
        <sensor name="mocap_top_cam" type="camera">
        <always_on>true</always_on>
        <update_rate>10</update_rate>
        <visualize>false</visualize>
        <topic>/mocap/cam_top/image</topic>
        <camera>
            <horizontal_fov>1.5708</horizontal_fov>
            <image><width>1600</width><height>1600</height><format>R8G8B8</format></image>
            <clip><near>0.1</near><far>30.0</far></clip>
            <camera_info_topic>/mocap/cam_top/camera_info</camera_info_topic>
        </camera>
        </sensor>
    </link>
    </model>

{boats_xml}
</world>
</sdf>
'''


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 KxK (2x2/3x3/4x4) 磁吸无人船集群 SDF (STL + 渲染加速)")
    parser.add_argument("--grid", type=int, default=3, choices=[2, 3, 4], help="阵列边长 K (2/3/4)")
    parser.add_argument("--stl", type=str, default="", help="可选：指定船体 STL 路径")
    args = parser.parse_args()
    stl_path = Path(args.stl).expanduser().resolve() if args.stl else None
    out_path = Path(__file__).resolve().parent / "swarm_3x3_world.sdf"
    sdf_text = build_sdf(grid_size=args.grid, stl_path=stl_path)
    out_path.write_text(sdf_text, encoding="utf-8")
    ET.parse(out_path)
    print(f"Generated valid {args.grid}x{args.grid} ({args.grid**2} USVs) STL + Fast-Render MoCap SDF: {out_path}")


if __name__ == "__main__":
    main()