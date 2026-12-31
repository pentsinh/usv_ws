import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _build_dynamic_nodes(context):
    current_dir = os.path.dirname(os.path.realpath(__file__))
    grid_size = int(LaunchConfiguration("grid_size").perform(context))
    num_boats = grid_size * grid_size
    use_mocap = LaunchConfiguration("use_mocap").perform(context)
    goal_x = LaunchConfiguration("goal_x").perform(context)
    goal_y = LaunchConfiguration("goal_y").perform(context)
    auto_assemble = LaunchConfiguration("auto_assemble").perform(context).lower() == "true"
    enable_foxglove = LaunchConfiguration("enable_foxglove").perform(context).lower() == "true"
    foxglove_port = int(LaunchConfiguration("foxglove_port").perform(context))

    bridge_args = [
        "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
        "/mocap/cam_top/image@sensor_msgs/msg/Image[gz.msgs.Image",
        "/mocap/cam_top/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
        "/world/swarm_3x3_world/wrench/persistent@ros_gz_interfaces/msg/EntityWrench]gz.msgs.EntityWrench",
        "/world/swarm_3x3_world/wrench/clear@ros_gz_interfaces/msg/Entity]gz.msgs.Entity",
    ]
    for i in range(num_boats):
        bridge_args.append(f"/swarm/usv_{i}/gt_odom@nav_msgs/msg/Odometry[gz.msgs.Odometry")
        for tag in ("left", "right", "front", "rear"):
            bridge_args.append(f"/swarm/usv_{i}/thruster_{tag}@std_msgs/msg/Float64]gz.msgs.Double")

    actions = [
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            name="swarm_gz_bridge",
            output="screen",
            arguments=bridge_args,
        ),
        TimerAction(
            period=2.5,
            actions=[
                ExecuteProcess(
                    cmd=[
                        "python3", os.path.join(current_dir, "swarm_mocap_server.py"),
                        "--ros-args", "-p", "use_sim_time:=true", "-p", f"grid_size:={grid_size}",
                    ],
                    output="screen",
                )
            ],
        ),
        TimerAction(
            period=3.0,
            actions=[
                ExecuteProcess(
                    cmd=[
                        "python3", os.path.join(current_dir, "swarm_magnetic_docking.py"),
                        "--ros-args", "-p", "use_sim_time:=true", "-p", f"grid_size:={grid_size}",
                    ],
                    output="screen",
                )
            ],
        ),
    ]

    if enable_foxglove:
        actions.append(
            Node(
                package="foxglove_bridge",
                executable="foxglove_bridge",
                name="foxglove_bridge",
                output="screen",
                parameters=[
                    {"port": foxglove_port},
                    {"use_sim_time": True},
                    {"send_buffer_limit": 10000000},
                ],
            )
        )

    if auto_assemble:
        actions.append(
            TimerAction(
                period=5.0,
                actions=[
                    ExecuteProcess(
                        cmd=[
                            "python3", os.path.join(current_dir, "swarm_3x3_assembly.py"),
                            "--ros-args",
                            "-p", "use_sim_time:=true",
                            "-p", f"grid_size:={grid_size}",
                            "-p", f"use_mocap:={use_mocap}",
                            "-p", f"goal_x:={goal_x}",
                            "-p", f"goal_y:={goal_y}",
                        ],
                        output="screen",
                    )
                ],
            )
        )
    return actions


def generate_launch_description():
    current_dir = os.path.dirname(os.path.realpath(__file__))
    default_world = os.path.join(current_dir, "swarm_3x3_world.sdf")

    ros_gz_sim_dir = get_package_share_directory("ros_gz_sim")
    gz_sim_launch = os.path.join(ros_gz_sim_dir, "launch", "gz_sim.launch.py")

    return LaunchDescription([
        DeclareLaunchArgument("grid_size", default_value="3", description="阵列边长 K (2=2x2, 3=3x3, 4=4x4)"),
        DeclareLaunchArgument("world", default_value=default_world),
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument("auto_assemble", default_value="true"),
        DeclareLaunchArgument("use_mocap", default_value="true"),
        DeclareLaunchArgument("enable_foxglove", default_value="true"),
        DeclareLaunchArgument("foxglove_port", default_value="8765"),
        DeclareLaunchArgument("goal_x", default_value="nan"),
        DeclareLaunchArgument("goal_y", default_value="nan"),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gz_sim_launch),
            condition=UnlessCondition(LaunchConfiguration("headless")),
            launch_arguments={"gz_args": ["-r ", LaunchConfiguration("world")]}.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gz_sim_launch),
            condition=IfCondition(LaunchConfiguration("headless")),
            launch_arguments={"gz_args": ["-s -r ", LaunchConfiguration("world")]}.items(),
        ),
        OpaqueFunction(function=_build_dynamic_nodes),
    ])