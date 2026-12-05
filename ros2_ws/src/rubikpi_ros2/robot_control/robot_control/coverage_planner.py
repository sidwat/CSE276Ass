"""
HW5 coverage planning: one edge pass around the arena, then boustrophedon lanes (no ROS).

The robot is a rectangle (Footprint) around the point it turns about. Everything it sweeps
counts as covered (the whole chassis width is the "brush"). Two insets from the walls follow
from it:

  c = radius + end_margin        where the robot may turn in place (corners swing out to radius)
                                 and where lanes end (it faces the wall there)
  e = half_width + wall_margin   where it may drive parallel to a wall (its side is half_width out)

The edge pass drives the four sides at inset e (jogging out to c at the corners to turn), so the
band [margin, margin + width] along every wall is swept. The lanes then cover the interior,
spaced s <= width - 2 * cross_track: two neighbouring lanes still overlap if each is off its
line by up to cross_track. The first lane overlaps the edge band by the same rule.

All coordinates are in the HW3/HW4 world frame: origin at the south-west arena corner, x east,
y north, metres, radians.
"""

from dataclasses import asdict, dataclass, field
import json
import math

import numpy as np

from robot_control.waypoint_controller import wrap_angle
from robot_control.world_model import world_from_dict, WorldError


@dataclass
class Footprint:
    """
    Chassis shape relative to the turning point (midpoint of the wheel axle).

    shape 'rect': a rectangle front / back / half_width from the turning point.
    shape 'disc': a round chassis of radius half_width centred on the turning point
    (Footprint.disc(r)); front and back are then r too.
    """

    front: float = 0.10       # m from the turning point to the front edge
    back: float = 0.06        # m to the back edge
    half_width: float = 0.08  # m to either side
    shape: str = 'rect'

    @classmethod
    def disc(cls, radius):
        return cls(front=radius, back=radius, half_width=radius, shape='disc')

    @classmethod
    def from_dict(cls, data):
        """Build one from {'radius': r} (round chassis) or {'front', 'back', 'half_width'}."""
        data = dict(data or {})
        if 'radius' in data:
            if len(data) > 1:
                raise WorldError('footprint: give either radius or front/back/half_width')
            return cls.disc(float(data['radius']))
        return cls(**{k: float(v) for k, v in data.items()})

    @property
    def is_disc(self):
        return self.shape == 'disc'

    @property
    def radius(self):
        """Distance to the farthest point: what a turn in place sweeps."""
        if self.is_disc:
            return self.half_width
        return math.hypot(max(self.front, self.back), self.half_width)

    @property
    def width(self):
        return 2.0 * self.half_width

    def corners(self, x, y, theta):
        """4x2 array of the rectangle's corners at pose (x, y, theta)."""
        c, s = math.cos(theta), math.sin(theta)
        local = np.array([[self.front, self.half_width], [self.front, -self.half_width],
                          [-self.back, -self.half_width], [-self.back, self.half_width]])
        return np.column_stack([x + c * local[:, 0] - s * local[:, 1],
                                y + s * local[:, 0] + c * local[:, 1]])

    def reach(self, theta, nx, ny):
        """How far the body extends from the turning point in the direction (nx, ny)."""
        if self.is_disc:
            return self.half_width
        c, s = math.cos(theta), math.sin(theta)
        best = -math.inf
        for u, v in ((self.front, self.half_width), (self.front, -self.half_width),
                     (-self.back, -self.half_width), (-self.back, self.half_width)):
            best = max(best, (c * u - s * v) * nx + (s * u + c * v) * ny)
        return best


# Inward normals of the four walls: west, east, south, north
WALLS = (('west', 1.0, 0.0), ('east', -1.0, 0.0), ('south', 0.0, 1.0), ('north', 0.0, -1.0))


def body_gaps(size, footprint, x, y, theta):
    """[(gap, wall, nx, ny)] for each wall: metres between the body and the wall (<0: outside)."""
    out = []
    for name, nx, ny in WALLS:
        centre = {'west': x, 'east': size - x, 'south': y, 'north': size - y}[name]
        out.append((centre - footprint.reach(theta, -nx, -ny), name, nx, ny))
    return out


def min_body_gap(size, footprint, x, y, theta):
    """(gap, wall, nx, ny) of the wall the body is closest to (or furthest past)."""
    return min(body_gaps(size, footprint, x, y, theta))


@dataclass
class CoverageConfig:
    footprint: Footprint = field(default_factory=Footprint)
    tool_width: float = 0.0     # m swept per lane; 0 = the whole chassis width
    cross_track: float = 0.04   # m, eps: lateral error each lane may have and still overlap
    wall_margin: float = 0.03   # m the body's side keeps from the edge when driving along it
    # m kept where it turns in place or drives at a wall (corners, lane ends): the along-track
    # estimate is the weaker one
    end_margin: float = 0.06
    edge_pass: bool = True      # sweep along the four walls before the lanes
    lane_axis: str = 'x'        # lanes run along x (east-west) or y (north-south)
    jog: float = 0.35           # m over which the edge pass moves between insets c and e
    strategy: str = 'lawnmower'  # or 'bounce' (random-bounce baseline)
    bounce_time: float = 480.0  # s the bounce baseline runs before docking

    @property
    def half_tool(self):
        return (self.tool_width or self.footprint.width) / 2.0

    @property
    def max_spacing(self):
        return 2.0 * self.half_tool - 2.0 * self.cross_track

    @classmethod
    def from_dict(cls, data):
        data = dict(data or {})
        fp = Footprint.from_dict(data.pop('footprint', None))
        kwargs = {}
        for name, default in vars(cls()).items():
            if name in data and name != 'footprint':
                kwargs[name] = type(default)(data.pop(name))
        if data:
            raise WorldError(f'unknown coverage keys {sorted(data)}')
        cfg = cls(footprint=fp, **kwargs)
        if cfg.lane_axis not in ('x', 'y'):
            raise WorldError('coverage.lane_axis must be x or y')
        if cfg.strategy not in ('lawnmower', 'bounce'):
            raise WorldError('coverage.strategy must be lawnmower or bounce')
        if cfg.max_spacing <= 0.01:
            raise WorldError(f'cross_track {cfg.cross_track} m leaves no lane spacing for a '
                             f'{2 * cfg.half_tool:.3f} m wide tool')
        return cfg


def load_coverage(path):
    """Read config/hw5_world.yaml: (World, CoverageConfig)."""
    import yaml
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise WorldError(f'{path}: not a yaml mapping')
    cfg = CoverageConfig.from_dict(data.get('coverage'))
    return world_from_dict(data, source=str(path)), cfg


@dataclass
class Leg:
    kind: str          # 'link', 'edge' or 'lane'
    a: tuple
    b: tuple
    lane: int = -1     # lane number for kind 'lane'

    @property
    def length(self):
        return math.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1])

    @property
    def heading(self):
        return math.atan2(self.b[1] - self.a[1], self.b[0] - self.a[0])


@dataclass
class CoveragePlan:
    size: float
    start: tuple
    dock: tuple
    legs: list
    spacing: float
    lanes: list          # lane coordinate (y for lane_axis x) of each lane
    insets: dict
    cfg: CoverageConfig

    def points(self):
        pts = [tuple(self.legs[0].a)] if self.legs else []
        for leg in self.legs:
            pts.append(tuple(leg.b))
        return pts

    def length(self, kinds=None):
        return sum(leg.length for leg in self.legs if kinds is None or leg.kind in kinds)

    def estimate_time(self, v, w_turn, turn_threshold=0.5, t_turn=0.5):
        """Seconds to drive the legs at v, turning in place at w_turn where they bend sharply."""
        t, heading = 0.0, self.start[2]
        for leg in self.legs:
            if leg.length < 1e-6:
                continue
            bend = abs(wrap_angle(leg.heading - heading))
            if bend > turn_threshold:
                t += bend / w_turn + t_turn
            t += leg.length / v
            heading = leg.heading
        return t

    def waypoints(self):
        """List the leg ends as waypoints with theta nan (pass-through), then the dock pose."""
        wps = [(leg.b[0], leg.b[1], float('nan')) for leg in self.legs if leg.length > 1e-6]
        return wps + [tuple(self.dock)]

    def to_dict(self):
        return {'size': self.size, 'start': list(self.start), 'dock': list(self.dock),
                'spacing': self.spacing, 'lanes': self.lanes, 'insets': self.insets,
                'legs': [{'kind': g.kind, 'a': list(g.a), 'b': list(g.b), 'lane': g.lane}
                         for g in self.legs],
                'config': {**{k: v for k, v in asdict(self.cfg).items() if k != 'footprint'},
                           'footprint': asdict(self.cfg.footprint)}}

    def save_json(self, path, extra=None):
        with open(path, 'w') as f:
            json.dump({**self.to_dict(), **(extra or {})}, f, indent=1)


def _edge_loop(size, c, e, jog):
    """Counter-clockwise loop from the SW corner (c, c) along the walls at inset e."""
    L = size
    if c - e < 0.005:  # body no wider sideways than its turning radius: no jog needed
        return [(c, c), (L - c, c), (L - c, L - c), (c, L - c), (c, c)]
    j = min(jog, (L - 2 * c) / 2.0 - 0.01)
    return [(c, c),
            (c + j, e), (L - c - j, e), (L - c, c),              # south wall, east
            (L - e, c + j), (L - e, L - c - j), (L - c, L - c),  # east wall, north
            (L - c - j, L - e), (c + j, L - e), (c, L - c),      # north wall, west
            (e, L - c - j), (e, c + j), (c, c)]                  # west wall, south


def plan_coverage(world, cfg):
    """Edge pass + boustrophedon lanes from world.start; ends where the last lane ends."""
    L = world.size
    fp = cfg.footprint
    m = cfg.wall_margin
    rho = cfg.half_tool
    eps = cfg.cross_track
    c = fp.radius + cfg.end_margin  # turn-in-place inset
    e = fp.half_width + m    # drive-along-the-wall inset
    if c >= L / 2.0:
        raise WorldError(f'a {fp.radius:.2f} m robot with a {m} m margin does not fit')

    swap = cfg.lane_axis == 'y'

    def out(p):
        return (p[1], p[0]) if swap else (p[0], p[1])

    # lane coordinates (planned as if lanes run along x)
    if cfg.edge_pass:
        # band swept by the edge pass along the south wall: up to e + rho (minus eps of error);
        # the first lane must reach down to it with its own eps of error
        lo = max(c, min(e + 2.0 * rho - 2.0 * eps, L / 2.0))
    else:
        lo = c
    hi = L - lo
    span = hi - lo
    if span <= 1e-6:
        lanes = [L / 2.0]
        spacing = 0.0
    else:
        n = math.ceil(span / cfg.max_spacing - 1e-9) + 1
        spacing = span / (n - 1)
        lanes = [lo + i * spacing for i in range(n)]

    pts, kinds = [], []
    if cfg.edge_pass:
        loop = _edge_loop(L, c, e, cfg.jog)
        pts.extend(loop)
        kinds.extend(['edge'] * (len(loop) - 1))
    lane_pts, lane_kinds, lane_ids = [], [], []
    for i, y in enumerate(lanes):
        a, b = ((c, y), (L - c, y)) if i % 2 == 0 else ((L - c, y), (c, y))
        lane_pts.extend([a, b])
        lane_kinds.extend(['link', 'lane'])
        lane_ids.extend([-1, i])

    legs = []
    start_xy = (world.start[0], world.start[1])
    prev = start_xy
    seq = [(p, 'edge', -1) for p in pts[1:]] if cfg.edge_pass else []
    first = out(pts[0]) if cfg.edge_pass else out(lane_pts[0])
    if math.hypot(first[0] - prev[0], first[1] - prev[1]) > 1e-3:
        legs.append(Leg('link', prev, first))
    prev = first
    for p, kind, lane in seq + list(zip(lane_pts, lane_kinds, lane_ids)):
        q = out(p)
        if math.hypot(q[0] - prev[0], q[1] - prev[1]) > 1e-6:
            legs.append(Leg(kind, prev, q, lane))
        prev = q

    dock_xy = out((c, c))
    dock_heading = math.pi / 2.0 if swap else 0.0
    insets = {'turn': c, 'side': e, 'first_lane': lo, 'radius': fp.radius,
              'half_tool': rho, 'max_spacing': cfg.max_spacing}
    return CoveragePlan(L, tuple(world.start), (dock_xy[0], dock_xy[1], dock_heading), legs,
                        spacing, lanes, insets, cfg)


def plan_min_body_gap(plan, step=0.01):
    """Smallest body-to-wall gap along the planned legs (heading = leg heading)."""
    fp = plan.cfg.footprint
    best = math.inf
    for leg in plan.legs:
        n = max(1, int(leg.length / step))
        for k in range(n + 1):
            x = leg.a[0] + (leg.b[0] - leg.a[0]) * k / n
            y = leg.a[1] + (leg.b[1] - leg.a[1]) * k / n
            best = min(best, min_body_gap(plan.size, fp, x, y, leg.heading)[0])
    return best


def plan_poses(plan, step=0.01, turn_step=0.05):
    """Dense (x, y, theta) samples of driving the plan: legs, plus turns in place between them."""
    poses = []
    heading = plan.start[2]
    for leg in plan.legs:
        if leg.length < 1e-6:
            continue
        bend = wrap_angle(leg.heading - heading)
        if abs(bend) > 1e-6:
            n = max(1, int(abs(bend) / turn_step))
            for k in range(1, n + 1):
                poses.append((leg.a[0], leg.a[1], heading + bend * k / n))
        heading = leg.heading
        n = max(1, int(leg.length / step))
        for k in range(n + 1):
            poses.append((leg.a[0] + (leg.b[0] - leg.a[0]) * k / n,
                          leg.a[1] + (leg.b[1] - leg.a[1]) * k / n, heading))
    return poses
