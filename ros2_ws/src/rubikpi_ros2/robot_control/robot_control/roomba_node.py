"""
HW5 coverage node: the velocity_control EKF and logging, driven by the subsumption layers.

  ros2 launch robot_control hw5_launch.py              (camera + apriltag + motors + this node)

The node is VelocityControlNode (robot_control/velocity_control.py) with its control loop
replaced: every cycle the EKF pose and covariance go to the behaviour arbiter
(robot_control/behaviors.py: Halt > EscapeFence > Relocalize > Dock > Cover), and the winning
layer's (v, w) is sent to the motors. The coverage plan comes from world_file
(config/hw5_world.yaml, robot_control/coverage_planner.py). Besides the usual trajectory.csv /
measurements.csv the run folder gets coverage_log.csv (pose, std, active layer and leg every
other cycle), which `hw5 eval` scores.
"""

import csv
import json
import os
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.parameter import Parameter
from robot_control.behaviors import BehaviorParams, build_arbiter, State
from robot_control.coverage_planner import load_coverage, plan_coverage
from robot_control.velocity_control import VelocityControlNode


class RoombaNode(VelocityControlNode):

    def __init__(self):
        super().__init__()
        defaults = BehaviorParams()
        for name, value in vars(defaults).items():
            if not self.has_parameter(name):
                self.declare_parameter(name, value)
        self.declare_parameter('strategy', '')        # '' = coverage.strategy of the world file
        self.declare_parameter('coverage_log_every', 2)  # control cycles per coverage_log row
        if self.world is None or self.ekf is None:
            raise RuntimeError('roomba_node needs world_file and use_vision:=true')
        params = BehaviorParams(**{name: type(value)(self.get_parameter(name).value)
                                   for name, value in vars(defaults).items()})
        _, cfg = load_coverage(self.world_file)
        self.strategy = str(self.get_parameter('strategy').value).strip() or cfg.strategy
        self.plan = plan_coverage(self.world, cfg)
        self.arbiter = build_arbiter(self.plan, params, self.controller.gains, self.strategy)
        self.cover = self.arbiter.layer('cover')
        self.t_begin = None
        self.cycle = 0
        self.last_layer = None
        self.log_every = max(1, int(self.get_parameter('coverage_log_every').value))
        self.coverage_file = self.coverage_log = None
        if getattr(self, 'run_dir', None):
            self.coverage_file = open(os.path.join(self.run_dir, 'coverage_log.csv'), 'w',
                                      newline='')
            self.coverage_log = csv.writer(self.coverage_file)
            self.coverage_log.writerow(['t', 'x', 'y', 'theta', 'std_x', 'std_y', 'std_theta',
                                        'layer', 'leg', 'v', 'w'])
            self.plan.save_json(os.path.join(self.run_dir, 'plan.json'))
        lanes = len(self.plan.lanes)
        self.get_logger().info(
            f'HW5 {self.strategy}: {len(self.plan.legs)} legs, {lanes} lanes at '
            f'{100 * self.plan.spacing:.1f} cm, {self.plan.length():.1f} m; cruise '
            f'{params.cruise_v:.2f} m/s; start ({self.x:.3f}, {self.y:.3f}, {self.theta:.3f})')

    def control_loop(self):
        now = time.monotonic()
        dt = now - self.last_time
        self.last_time = now
        self.integrate_pose(dt)
        self.log_trajectory(now)
        if self.finished:
            self.send(0.0, 0.0)
            return
        if now < self.hold_until:
            self.send(0.0, 0.0)
            self.write_coverage_row(now, 'wait', 0.0, 0.0)
            return
        if self.t_begin is None:
            self.t_begin = now
        state = State(now - self.t_begin, dt, self.x, self.y, self.theta, self.ekf.sigma.copy(),
                      now - max(self.last_fix, self.t_begin))
        v, w = self.arbiter.step(state)
        layer = self.arbiter.active
        if layer != self.last_layer:
            self.get_logger().info(
                f'[{state.t:6.1f} s] {layer} (leg {self.cover.leg_index}/{len(self.plan.legs)}) '
                f'at ({self.x:.2f}, {self.y:.2f}, {self.theta:.2f}), std '
                f'{100 * state.pos_std:.1f} cm / {state.theta_std:.2f} rad')
            self.last_layer = layer
        self.write_coverage_row(now, layer, v, w)
        if self.arbiter.halted:
            reason = self.arbiter.layer('halt').reason
            log = self.get_logger().info if reason == 'done' else self.get_logger().error
            log(f'Halt: {reason}')
            self.finished = True
            v = w = 0.0
        self.send(v, w)

    def write_coverage_row(self, now, layer, v, w):
        self.cycle += 1
        if not self.coverage_log or (self.cycle % self.log_every and layer != 'halt'):
            return
        std = self.ekf.std
        t = now - self.t_begin if self.t_begin is not None else now - self.hold_until
        self.coverage_log.writerow(
            [f'{t:.3f}', f'{self.x:.4f}', f'{self.y:.4f}', f'{self.theta:.4f}']
            + [f'{s:.4f}' for s in std] + [layer, self.cover.leg_index, f'{v:.3f}', f'{w:.3f}'])

    def write_run_info(self):
        info = dict(getattr(self, 'run_info', {}))
        bb = {k: v for k, v in self.arbiter.bb.items() if isinstance(v, (int, float))}
        info.update({'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'simulated': False,
                     'strategy': self.strategy,
                     'completed': self.arbiter.layer('halt').reason == 'done',
                     'halt_reason': self.arbiter.layer('halt').reason,
                     'legs_done': self.cover.leg_index, 'legs': len(self.plan.legs),
                     'final_pose': [self.x, self.y, self.theta], 'blackboard': bb,
                     'time_in': self.arbiter.time_in})
        try:
            with open(os.path.join(self.run_dir, 'run_info.json'), 'w') as f:
                json.dump(info, f, indent=1)
        except (OSError, AttributeError):
            pass

    def destroy_node(self):
        try:
            self.send(0.0, 0.0)
        except Exception:  # noqa: BLE001
            pass
        if self.coverage_file:
            self.coverage_file.close()
            self.coverage_file = self.coverage_log = None
        run_dir = getattr(self, 'run_dir', None)
        evaluate = bool(self.get_parameter('post_run_eval').value)
        # the parent closes its logs and writes run_info (ours); its own post-run hook runs
        # hw4 eval on world runs, so switch it off and start hw5 eval instead
        self.set_parameters([Parameter('post_run_eval', value=False)])
        super().destroy_node()
        if run_dir and evaluate:
            self.start_post_run_eval(run_dir, tool='robot_control.hw5_tool')


def main(args=None):
    rclpy.init(args=args)
    node = RoombaNode()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
        # flush the last commands (stop) and logs before leaving
        node.send(0.0, 0.0)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    main()
