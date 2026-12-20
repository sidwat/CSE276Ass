"""
HW5 coverage run: plan from the world file, then camera + apriltag + motors + roomba_node.

  ros2 launch robot_control hw5_launch.py
  ros2 launch robot_control hw5_launch.py strategy:=bounce record_bag:=true run_tag:=try2
  ros2 launch robot_control hw5_launch.py cruise_v:=0.3

At launch the planner (robot_control/hw5_tool.py) reads world_file (default:
config/hw5_world.yaml), plans the edge pass + lanes and writes them into a new run folder
<workspace>/hw5_logs/<strategy>_<date>_<time>[_tag]/ (plan.json, plan.png, waypoints). The node
starts from the world's start pose, localises against the world's landmarks, runs the behaviour
layers, logs into the same folder and, when it exits, `hw5 eval` scores the folder
(auto_eval:=false to skip).
"""

import os
import shutil

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction,
    RegisterEventHandler, Shutdown)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

BAG_TOPICS = ['/tf', '/detections', '/motor_commands', '/imu_data', '/camera/camera_info',
              '/rosout']


def launch_setup(context):
    def arg(name):
        return context.launch_configurations[name]

    from robot_control import hw5_tool
    from robot_control.coverage_planner import load_coverage, plan_coverage

    world_file = os.path.realpath(os.path.expanduser(arg('world_file')
                                                     or hw5_tool.default_world_file()))
    params_file = os.path.realpath(os.path.expanduser(arg('params_file')
                                                      or hw5_tool.default_params_file()))
    world, cfg = load_coverage(world_file)
    strategy = arg('strategy') or cfg.strategy
    log_dir = os.path.expanduser(arg('log_dir')) if arg('log_dir') else hw5_tool.logs_dir()
    name = hw5_tool.run_name(strategy, arg('run_tag'))
    run_dir = os.path.join(log_dir, name)

    # Plan now, so every run folder holds exactly the plan that was driven
    params = hw5_tool.load_params(params_file)
    if arg('cruise_v'):
        params['cruise_v'] = float(arg('cruise_v'))
    plan = plan_coverage(world, cfg)
    wp_file, summary, png = hw5_tool.write_plan(world, plan, params, run_dir,
                                                plot=arg('plot').lower() == 'true')
    shutil.copy(params_file, os.path.join(run_dir, 'params.yaml'))
    print(f'[hw5] {strategy}: ' + hw5_tool.format_plan_summary(summary)
          + f'\n[hw5] world: {world_file}\n[hw5] run folder: {run_dir}', flush=True)

    overrides = {
        'waypoints_file': wp_file,
        'world_file': world_file,
        'log_dir': log_dir,
        'run_name': name,
        'path_name': strategy,
        'strategy': strategy,
        'post_run_eval': arg('auto_eval').lower() == 'true',
    }
    if arg('cruise_v'):
        overrides['cruise_v'] = float(arg('cruise_v'))
    if arg('initial_pose'):
        overrides['initial_pose'] = arg('initial_pose')

    node = Node(
        package='robot_control',
        executable='roomba_node',
        name='velocity_control_node',
        output='screen',
        emulate_tty=True,
        parameters=[params_file, overrides],
    )
    actions = [
        node,
        RegisterEventHandler(OnProcessExit(
            target_action=node, on_exit=[Shutdown(reason='Coverage node exited')])),
    ]
    if arg('record_bag').lower() == 'true':
        topics = list(BAG_TOPICS)
        if arg('record_images').lower() == 'true':
            topics.append('/camera/image_raw/compressed')
        actions.append(ExecuteProcess(
            cmd=['ros2', 'bag', 'record', '-o', os.path.join(run_dir, 'bag')] + topics,
            output='screen'))
    return actions


def generate_launch_description():
    args = [
        DeclareLaunchArgument('strategy', default_value='',
                              description='lawnmower or bounce (default: from the world file)'),
        DeclareLaunchArgument('world_file', default_value='',
                              description='world yaml (default: config/hw5_world.yaml)'),
        DeclareLaunchArgument('params_file', default_value='',
                              description='node parameters (default: config/hw5.yaml)'),
        DeclareLaunchArgument('cruise_v', default_value='',
                              description='m/s along lanes (default: from the params file)'),
        DeclareLaunchArgument('initial_pose', default_value='',
                              description='"x,y,theta" overriding the world start pose'),
        DeclareLaunchArgument('record_bag', default_value='false'),
        DeclareLaunchArgument('record_images', default_value='false'),
        DeclareLaunchArgument('log_dir', default_value='',
                              description='runs folder (default: <workspace>/hw5_logs)'),
        DeclareLaunchArgument('run_tag', default_value='',
                              description='optional suffix for the run folder name'),
        DeclareLaunchArgument('plot', default_value='true',
                              description='write plan.png at launch (needs matplotlib)'),
        DeclareLaunchArgument('auto_eval', default_value='true',
                              description='run hw5 eval on the run folder when it ends'),
    ]
    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('robot_vision_camera'), 'launch', 'robot_vision_camera.launch.py'])),
        launch_arguments={'image_rectify': 'true'}.items(),
    )
    apriltag = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('apriltag_ros'), 'launch', 'apriltag_launch.py'])),
    )
    motor_node = Node(
        package='robot_control',
        executable='motor_control',
        name='motor_controller_node',
        output='screen',
        emulate_tty=True,
    )
    shutdown_when_motor_exits = RegisterEventHandler(OnProcessExit(
        target_action=motor_node, on_exit=[Shutdown(reason='Motor controller exited')]))
    return LaunchDescription(args + [
        camera,
        apriltag,
        motor_node,
        shutdown_when_motor_exits,
        OpaqueFunction(function=launch_setup),
    ])
