"""
HW5 subsumption controller: behaviour layers and a fixed-priority arbiter (no ROS dependencies).

Every control cycle the arbiter asks the layers, highest first, for a command. A layer either
returns (v, w) or None (pass). The first layer that returns a command wins and suppresses all
layers below it; those are told so (suppressed()) and do not run this cycle.

  4 Halt          mission done, body far past the arena edge, no tag for too long, time limit
  3 EscapeFence   the estimated body crossed the virtual fence: turn and drive back inside
  2 Relocalize    the pose estimate is too uncertain: stop, turn in steps until a tag is seen
  1 Dock          coverage finished: drive back to the dock pose
  0 Cover         lawnmower: track the planned legs; bounce: drive straight, new heading
                  after each escape (random-bounce baseline)

The layers share a small blackboard dict (coverage_done, mission_done, escape normal, counters).
"""

from dataclasses import dataclass
import math
import random

import numpy as np

from robot_control.coverage_planner import body_gaps
from robot_control.waypoint_controller import clamp, Gains, WaypointController, wrap_angle


@dataclass
class BehaviorParams:
    # Cover: line tracking (speeds in m/s, rates in rad/s)
    cruise_v: float = 0.25          # m/s along legs
    approach_v: float = 0.20        # m/s over the last approach_dist of a leg before a sharp turn
    approach_dist: float = 0.10     # m
    k_heading: float = 2.5          # rad/s of turn rate per rad of heading error while driving
    max_drive_w: float = 0.8        # rad/s cap while driving
    cross_gain: float = 5.0         # rad of heading correction per m of cross-track error
    max_cross_angle: float = 0.6    # rad, cap of that correction
    turn_threshold: float = 0.45    # rad: larger heading errors are fixed by turning in place
    end_tolerance: float = 0.02     # m: a leg is done this close to its end (along the leg)
    # Edge legs: shift the line inward by edge_k_sigma * (pose std toward the wall) minus the
    # wall margin already planned, so the robot hugs the wall only as closely as it knows where
    # it is (sideways position along a wall is the weakly observed one)
    edge_k_sigma: float = 1.0
    # EscapeFence
    fence_inset: float = 0.0        # m inside the arena edge where the fence lies
    escape_tolerance: float = 0.03  # m the estimated body may be past the fence before escaping
    escape_release: float = 0.04    # m it must be back inside (past the trigger) to let go
    escape_k: float = 0.0           # sigmas of the pose std along the wall normal added
    escape_v: float = 0.20          # m/s while driving back in
    escape_timeout: float = 10.0    # s before it gives up and lets the layers below try
    # Relocalize
    reloc_sigma: float = 0.12       # m of position std that triggers it
    reloc_theta: float = 0.30       # rad of heading std: stop and confirm with a tag
    reloc_theta_lost: float = 0.80  # rad of heading std: search
    confirm_time: float = 1.5       # s to wait for a confirming sighting
    reloc_release: float = 0.07     # m of position std at which it lets go
    reloc_max_turn: float = 6.3     # rad of searching before giving up
    reloc_cooldown: float = 8.0     # s before it may trigger again after giving up
    # Halt
    guard_gap: float = -0.10        # m: body this far past the arena edge ...
    guard_cycles: int = 6           # ... for this many cycles stops the run
    lost_timeout: float = 45.0      # s without an accepted tag sighting stops the run
    max_run_time: float = 1500.0    # s
    # bounce baseline
    bounce_spread: float = 1.2      # rad: new heading = inward normal +- this (uniform)
    seed: int = 0


@dataclass
class State:
    t: float              # s since the controller started
    dt: float
    x: float
    y: float
    theta: float
    cov: np.ndarray       # 3x3 EKF covariance of (x, y, theta)
    since_fix: float      # s since the last accepted tag sighting

    @property
    def pose(self):
        return self.x, self.y, self.theta

    @property
    def pos_std(self):
        return math.sqrt(max(self.cov[0, 0], self.cov[1, 1]))

    @property
    def theta_std(self):
        return math.sqrt(self.cov[2, 2])

    def std_along(self, nx, ny):
        n = np.array([nx, ny])
        return math.sqrt(max(0.0, float(n @ self.cov[:2, :2] @ n)))


def turn_rate(err, gains):
    return math.copysign(clamp(gains.k_w * abs(err), gains.min_w, gains.max_w), err)


class Behavior:
    name = 'behavior'

    def update(self, s, bb):
        """Return (v, w) to take control, or None to pass."""
        return None

    def suppressed(self, s, bb):
        """Note that a higher layer has control this cycle."""


class Halt(Behavior):
    name = 'halt'

    def __init__(self, size, footprint, p):
        self.size, self.fp, self.p = size, footprint, p
        self.reason = None
        self.breach = 0

    def update(self, s, bb):
        if self.reason is None:
            gap = min(body_gaps(self.size, self.fp, *s.pose))[0]
            self.breach = self.breach + 1 if gap < self.p.guard_gap else 0
            if bb.get('mission_done'):
                self.reason = 'done'
            elif self.breach >= self.p.guard_cycles:
                self.reason = f'body {-gap:.2f} m past the arena edge'
            elif s.since_fix > self.p.lost_timeout:
                self.reason = f'no tag seen for {s.since_fix:.0f} s'
            elif s.t > self.p.max_run_time:
                self.reason = 'time limit'
        return (0.0, 0.0) if self.reason else None


class EscapeFence(Behavior):
    """Turn to face the inward normal of the crossed wall and drive back inside."""

    name = 'escape'

    def __init__(self, size, footprint, p, gains):
        self.size, self.fp, self.p, self.gains = size, footprint, p, gains
        self.active = False
        self.since = 0.0
        self.turning = True

    def margin(self, s):
        """Return (body distance inside the fence minus k sigma, nx, ny) for the worst wall."""
        worst = None
        for gap, _, nx, ny in body_gaps(self.size, self.fp, *s.pose):
            d = gap - self.p.fence_inset - self.p.escape_k * s.std_along(nx, ny)
            if worst is None or d < worst[0]:
                worst = (d, nx, ny)
        return worst

    def update(self, s, bb):
        d, nx, ny = self.margin(s)
        if not self.active:
            if d >= -self.p.escape_tolerance:
                return None
            self.active, self.since, self.turning = True, s.t, True
            bb['escapes'] = bb.get('escapes', 0) + 1
        elif d > -self.p.escape_tolerance + self.p.escape_release or (
                s.t - self.since > self.p.escape_timeout):
            self.active = False
            bb['bounced'] = True
            bb['escape_normal'] = (nx, ny)
            return None
        bb['escape_normal'] = (nx, ny)
        err = wrap_angle(math.atan2(ny, nx) - s.theta)
        if self.turning and abs(err) < self.gains.heading_tolerance * 2.0:
            self.turning = False
        elif not self.turning and abs(err) > self.p.turn_threshold:
            self.turning = True
        if self.turning:
            return 0.0, turn_rate(err, self.gains)
        return self.p.escape_v, clamp(self.p.k_heading * err, -self.p.max_drive_w,
                                      self.p.max_drive_w)


class Relocalize(Behavior):
    """
    Get the pose estimate back before driving on it.

    confirm: after a turn in place the heading std is above reloc_theta (every turn inflates
             it). Stop and look for up to confirm_time; the robot usually faces a wall of tags.
             If none is seen it drives on (blocked until the next turn): lane tracking keeps
             correcting from the tags it sees while driving.
    search:  position std above reloc_sigma or heading std above reloc_theta_lost: really lost.
             Look, turn a step, look again, until a tag pulls the estimate back.
    """

    name = 'relocalize'

    def __init__(self, p, gains):
        self.p, self.gains = p, gains
        self.mode = None
        self.timer = 0.0
        self.turned = 0.0
        self.cooldown_until = -math.inf
        self.confirm_blocked = False

    @property
    def active(self):
        return self.mode is not None

    def update(self, s, bb):
        p = self.p
        if bb.get('turning'):
            self.confirm_blocked = False
        if self.mode is None:
            # A turn in place always inflates the heading std; let it finish (it only rotates)
            # and judge the estimate when the robot is about to drive
            if bb.get('turning') or s.t < self.cooldown_until:
                return None
            if s.pos_std > p.reloc_sigma or s.theta_std > p.reloc_theta_lost:
                self.mode = 'search'
                bb['relocalizations'] = bb.get('relocalizations', 0) + 1
            elif s.theta_std > p.reloc_theta and not self.confirm_blocked:
                self.mode = 'confirm'
                bb['confirms'] = bb.get('confirms', 0) + 1
            else:
                return None
            self.timer, self.turned = 0.0, 0.0
        if s.pos_std < p.reloc_release and s.theta_std < p.reloc_theta / 2.0:
            self.mode = None
            return None
        self.timer += s.dt
        if self.mode == 'confirm':
            if self.timer > p.confirm_time:
                self.mode = None
                self.confirm_blocked = True
                return None
            return 0.0, 0.0
        if self.turned > p.reloc_max_turn:
            self.mode = None
            self.cooldown_until = s.t + p.reloc_cooldown
            bb['relocalize_failed'] = bb.get('relocalize_failed', 0) + 1
            return None
        # look first (the robot usually faces tags already), then turn a step, look again
        g = self.gains
        if self.timer % (g.search_turn_time + g.search_look_time) < g.search_look_time:
            return 0.0, 0.0
        self.turned += g.min_w * s.dt
        return 0.0, g.min_w


class Dock(Behavior):
    name = 'dock'

    def __init__(self, dock_pose, gains):
        self.controller = WaypointController([tuple(dock_pose)], gains)

    def update(self, s, bb):
        if not bb.get('coverage_done') or bb.get('mission_done'):
            return None
        v, w, _ = self.controller.update(s.x, s.y, s.theta, s.dt,
                                         heading_confirmed=s.since_fix < 1.0)
        if self.controller.done:
            bb['mission_done'] = True
            return 0.0, 0.0
        return v, w


class LegTracker:
    """
    Follow straight legs: turn in place to a leg's direction, then drive along its line.

    While driving, the heading target is the leg direction minus a correction proportional to
    the cross-track error (capped), so the robot converges back onto the line instead of only
    aiming at the leg's end. A leg is done once the robot is within end_tolerance of its end,
    measured along the leg, so an overshoot or a sideways offset never sends it back.
    """

    def __init__(self, legs, p, gains, size=None, wall_margin=0.0):
        self.legs, self.p, self.gains = legs, p, gains
        self.index = 0
        self.turning = True
        self.max_cross = {}   # lane number -> worst |cross-track| while driving it (estimate)
        self.wall_margin = wall_margin
        self.edge_offset = 0.0  # m the current edge line is shifted inward (for logs/tests)
        # edge legs: inward normal of the wall they run along, and which side of the leg it is
        self.wall = {}
        if size is not None:
            for i, leg in enumerate(legs):
                if leg.kind != 'edge' or leg.length < 1e-6:
                    continue
                mx, my = (leg.a[0] + leg.b[0]) / 2.0, (leg.a[1] + leg.b[1]) / 2.0
                d, nx, ny = min((mx, 1.0, 0.0), (size - mx, -1.0, 0.0), (my, 0.0, 1.0),
                                (size - my, 0.0, -1.0))
                ux = (leg.b[0] - leg.a[0]) / leg.length
                uy = (leg.b[1] - leg.a[1]) / leg.length
                self.wall[i] = (nx, ny, 1.0 if -uy * nx + ux * ny > 0 else -1.0)

    @property
    def done(self):
        return self.index >= len(self.legs)

    def interrupt(self):
        self.turning = True

    def _geometry(self, leg, x, y):
        ux, uy = leg.b[0] - leg.a[0], leg.b[1] - leg.a[1]
        length = math.hypot(ux, uy)
        ux, uy = ux / length, uy / length
        rx, ry = x - leg.a[0], y - leg.a[1]
        return length, rx * ux + ry * uy, ux * ry - uy * rx, math.atan2(uy, ux)

    def update(self, x, y, theta, cov=None):
        p = self.p
        while not self.done:
            leg = self.legs[self.index]
            if leg.length < 1e-6:
                self.index += 1
                continue
            length, along, cross, psi = self._geometry(leg, x, y)
            if along >= length - p.end_tolerance:
                self.index += 1
                continue
            break
        if self.done:
            return 0.0, 0.0
        self.edge_offset = 0.0
        if cov is not None and self.index in self.wall and p.edge_k_sigma > 0.0:
            nx, ny, side = self.wall[self.index]
            std_n = math.sqrt(max(0.0, nx * nx * cov[0, 0] + 2 * nx * ny * cov[0, 1]
                                  + ny * ny * cov[1, 1]))
            self.edge_offset = max(0.0, p.edge_k_sigma * std_n - self.wall_margin)
            cross -= side * self.edge_offset   # the line moves to the inward side
        target = psi - clamp(math.atan(p.cross_gain * cross), -p.max_cross_angle,
                             p.max_cross_angle)
        err = wrap_angle(target - theta)
        if self.turning:
            if abs(err) < self.gains.heading_tolerance:
                self.turning = False
            else:
                return 0.0, turn_rate(err, self.gains)
        elif abs(err) > p.turn_threshold:
            self.turning = True
            return 0.0, turn_rate(err, self.gains)
        if leg.kind == 'lane':
            self.max_cross[leg.lane] = max(self.max_cross.get(leg.lane, 0.0), abs(cross))
        remaining = length - along
        v = p.cruise_v
        if remaining < p.approach_dist and self._sharp_turn_after():
            v = min(v, p.approach_v)
        return v, clamp(p.k_heading * err, -p.max_drive_w, p.max_drive_w)

    def _sharp_turn_after(self):
        if self.index + 1 >= len(self.legs):
            return True
        a, b = self.legs[self.index], self.legs[self.index + 1]
        return abs(wrap_angle(b.heading - a.heading)) > self.p.turn_threshold


class Cover(Behavior):
    name = 'cover'

    def __init__(self, plan, p, gains, strategy='lawnmower', bounce_time=480.0):
        self.strategy = strategy
        self.p, self.gains = p, gains
        self.tracker = LegTracker(plan.legs, p, gains, plan.size, plan.cfg.wall_margin)
        self.bounce_time = bounce_time
        self.rng = random.Random(p.seed)
        self.heading = None
        self.turning = True
        self.t0 = None

    @property
    def leg_index(self):
        return self.tracker.index

    def suppressed(self, s, bb):
        self.tracker.interrupt()
        self.turning = True

    def update(self, s, bb):
        if bb.get('coverage_done'):
            return None
        if self.strategy == 'lawnmower':
            if self.tracker.done:
                bb['coverage_done'] = True
                bb['turning'] = False
                return None
            v, w = self.tracker.update(s.x, s.y, s.theta, s.cov)
            bb['turning'] = v == 0.0 and w != 0.0
            return v, w
        # bounce baseline: straight lines, a new random inward heading after every escape
        if self.t0 is None:
            self.t0 = s.t
            self.heading = s.theta
        if s.t - self.t0 > self.bounce_time:
            bb['coverage_done'] = True
            return None
        if bb.pop('bounced', False):
            nx, ny = bb.get('escape_normal', (math.cos(s.theta), math.sin(s.theta)))
            self.heading = math.atan2(ny, nx) + self.rng.uniform(-self.p.bounce_spread,
                                                                 self.p.bounce_spread)
            self.turning = True
        err = wrap_angle(self.heading - s.theta)
        if self.turning:
            if abs(err) < self.gains.heading_tolerance:
                self.turning = False
            else:
                bb['turning'] = True
                return 0.0, turn_rate(err, self.gains)
        bb['turning'] = False
        return self.p.cruise_v, clamp(self.p.k_heading * err, -self.p.max_drive_w,
                                      self.p.max_drive_w)


class Arbiter:
    def __init__(self, layers):
        self.layers = list(layers)   # highest priority first
        self.bb = {}
        self.active = None
        self.time_in = {b.name: 0.0 for b in self.layers}
        self.time_in['idle'] = 0.0

    def step(self, s):
        for k, b in enumerate(self.layers):
            out = b.update(s, self.bb)
            if out is not None:
                for lower in self.layers[k + 1:]:
                    lower.suppressed(s, self.bb)
                self.active = b.name
                self.time_in[b.name] += s.dt
                return out
        self.active = 'idle'
        self.time_in['idle'] += s.dt
        return 0.0, 0.0

    def layer(self, name):
        return next(b for b in self.layers if b.name == name)

    @property
    def halted(self):
        return self.layer('halt').reason is not None


def build_arbiter(plan, p, gains=None, strategy=None):
    """Build the five layers for a plan (strategy defaults to the plan's config)."""
    gains = gains or Gains()
    cfg = plan.cfg
    strategy = strategy or cfg.strategy
    fp = cfg.footprint
    if strategy == 'bounce' and p.fence_inset == 0.0:
        # the baseline bounces off the planned margin, not the arena edge
        p = BehaviorParams(**{**vars(p), 'fence_inset': cfg.wall_margin, 'escape_tolerance': 0.0})
    return Arbiter([
        Halt(plan.size, fp, p),
        EscapeFence(plan.size, fp, p, gains),
        Relocalize(p, gains),
        Dock(plan.dock, gains),
        Cover(plan, p, gains, strategy, cfg.bounce_time),
    ])
