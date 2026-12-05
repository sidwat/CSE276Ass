from glob import glob

from setuptools import find_packages, setup

package_name = 'robot_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*')),
    ],
    install_requires=[
        'setuptools',
        'pyserial>=3.5',
        'pynput>=1.7.0',
        'numpy>=1.20.0',
    ],
    zip_safe=True,
    maintainer='root',
    maintainer_email='chl235@ucsd.edu',
    description='Robot motor controller with keyboard input for ROS2',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'motor_control = robot_control.motor_control:main',
            'keyboard_control = robot_control.keyboard_control:main',
            'velocity_control = robot_control.velocity_control:main',
            'calibrate_motion = robot_control.calibrate_motion:main',
            'plot_trajectory = robot_control.plot_trajectory:main',
            'simulate_slam = robot_control.simulate_slam:main',
            'evaluate_slam = robot_control.evaluate_slam:main',
            'hw3 = robot_control.hw3_tool:main',
            'hw4 = robot_control.hw4_tool:main',
            'hw4_slam = robot_control.hw4_slam_tool:main',
            'roomba_node = robot_control.roomba_node:main',
            'hw5 = robot_control.hw5_tool:main',
        ],
    },
)
