import dataclasses
import math
import os

import numpy as np
import pytest
from robot_control.behaviors import (
    Arbiter, Behavior, BehaviorParams, build_arbiter, EscapeFence, Halt, LegTracker, Relocalize,
    State)
from robot_control.coverage_map import CoverageGrid
from robot_control.coverage_planner import (
    body_gaps, CoverageConfig, Footprint, Leg, load_coverage, plan_coverage, plan_min_body_gap,
    plan_poses)
from robot_control.hw4_tool import load_params
from robot_control.hw5_tool import plan_summary, sim_metrics, simulate
from robot_control.waypoint_controller import Gains, wrap_angle
from robot_control.world_model import World, WorldError

CONFIG = os.path.join(os.path.dirname(__file__), '..', 'config')
L = 3.048
FP = Footprint(front=0.10, back=0.06, half_width=0.08)


def make(cfg=None, start=(0.21, 0.21, 0.0)):
    cfg = cfg or CoverageConfig(footprint=FP)
    world = World(L, [], FP.radius, start, start, {}, {}, 'test')
    return world, cfg, plan_coverage(world, cfg)


def state(x=1.5, y=1.5, theta=0.0, std=(0.02, 0.02, 0.02), t=0.0, dt=0.05, since_fix=0.0):
    return State(t, dt, x, y, theta, np.diag(np.square(std)), since_fix)


# --- footprint and fence -------------------------------------------------------------------------

def test_footprint_radius_and_reach():
    assert FP.radius == pytest.approx(math.hypot(0.10, 0.08))
    assert FP.reach(0.0, 1.0, 0.0) == pytest.approx(0.10)     # facing east: front reaches east
    assert FP.reach(0.0, -1.0, 0.0) == pytest.approx(0.06)
    assert FP.reach(0.0, 0.0, 1.0) == pytest.approx(0.08)
    assert FP.reach(math.pi / 4, 1.0, 0.0) == pytest.approx(FP.radius * math.cos(
        math.pi / 4 - math.atan2(0.08, 0.10)))


def test_body_gaps_sign_and_wall():
    gap, wall, nx, ny = min(body_gaps(L, FP, 0.05, 1.5, 0.0))   # back 6 cm, centre 5 cm in
    assert wall == 'west' and gap == pytest.approx(-0.01) and (nx, ny) == (1.0, 0.0)
    gap, wall, _, _ = min(body_gaps(L, FP, 1.5, L - 0.09, 0.0))
    assert wall == 'north' and gap == pytest.approx(0.01)


def test_config_rejects_a_spacing_that_cannot_overlap():
    with pytest.raises(WorldError):
        CoverageConfig.from_dict({'footprint': {'half_width': 0.05}, 'cross_track': 0.05})
    with pytest.raises(WorldError):
        CoverageConfig.from_dict({'lane_axis': 'z'})


# --- planner -------------------------------------------------------------------------------------

def test_lanes_respect_spacing_insets_and_alternate():
    world, cfg, plan = make()
    lanes = [g for g in plan.legs if g.kind == 'lane']
    assert len(lanes) == len(plan.lanes) >= 2
    assert plan.spacing <= cfg.max_spacing + 1e-9
    assert all(abs(b - a - plan.spacing) < 1e-9 for a, b in zip(plan.lanes, plan.lanes[1:]))
    c = FP.radius + cfg.end_margin
    for i, g in enumerate(lanes):
        assert min(g.a[0], g.b[0]) == pytest.approx(c)
        assert max(g.a[0], g.b[0]) == pytest.approx(L - c)
        assert (g.b[0] > g.a[0]) == (i % 2 == 0)              # boustrophedon
    assert plan.lanes[0] == pytest.approx(L - plan.lanes[-1])  # symmetric
    # the first lane still overlaps the edge band if both are off by cross_track
    e = FP.half_width + cfg.wall_margin
    assert plan.lanes[0] - cfg.half_tool + cfg.cross_track <= e + cfg.half_tool - cfg.cross_track
    assert plan.legs[0].a == pytest.approx(world.start[:2])
    for a, b in zip(plan.legs, plan.legs[1:]):
        assert b.a == pytest.approx(a.b)                       # continuous


def test_planned_body_never_far_past_the_edge():
    _, cfg, plan = make()
    # jogs tilt the body toward the wall by a few degrees: allow 2 cm inside the margin
    assert plan_min_body_gap(plan) > cfg.wall_margin - 0.02


def test_lane_axis_y_is_the_transpose():
    _, _, px = make()
    _, _, py = make(CoverageConfig(footprint=FP, lane_axis='y'))
    lx = [g for g in px.legs if g.kind == 'lane']
    ly = [g for g in py.legs if g.kind == 'lane']
    assert len(lx) == len(ly)
    assert ly[0].a == pytest.approx((lx[0].a[1], lx[0].a[0]))


def test_nominal_plan_covers_all_but_the_margins():
    world, cfg, plan = make()
    g = CoverageGrid(L, res=0.01)
    g.stamp_path(plan_poses(plan), FP)
    ceiling = (L - 2 * cfg.wall_margin) ** 2 / L ** 2
    assert ceiling - 0.03 < g.fraction() <= ceiling + 0.005
    inset = FP.radius + cfg.end_margin
    assert g.interior_holes(inset) == []


def test_guaranteed_bound_below_nominal_and_no_interior_holes():
    world, cfg, plan = make()
    nominal = CoverageGrid(L)
    nominal.stamp_path(plan_poses(plan), FP)
    bound = CoverageGrid(L)
    bound.stamp_path(plan_poses(plan), FP, shrink=cfg.cross_track)
    assert bound.fraction() < nominal.fraction()
    # lanes spaced width - 2 eps: the shrunk footprints still touch, so no gaps between lanes
    assert bound.interior_holes(0.4, min_area=0.0004) == []


def test_without_edge_pass_lanes_start_at_the_turn_inset():
    cfg = CoverageConfig(footprint=FP, edge_pass=False)
    _, _, plan = make(cfg)
    assert plan.lanes[0] == pytest.approx(FP.radius + cfg.end_margin)
    assert not any(g.kind == 'edge' for g in plan.legs)


def test_world_file_loads_and_plans():
    world, cfg = load_coverage(os.path.join(CONFIG, 'hw5_world.yaml'))
    assert len(world.landmarks) == 12
    assert world.robot_radius == pytest.approx(cfg.footprint.radius)
    plan = plan_coverage(world, cfg)
    s = plan_summary(world, plan, load_params(os.path.join(CONFIG, 'hw5.yaml')))
    assert s['coverage_guaranteed'] < s['coverage_nominal'] <= s['coverage_ceiling'] + 0.005
    assert s['coverage_nominal'] > 0.9
    # the plan starts with a short link from the taped start spot to the SW turn inset
    c = cfg.footprint.radius + cfg.end_margin
    assert plan.legs[0].a == pytest.approx(world.start[:2])
    assert plan.legs[0].length < 0.15 and plan.legs[1].a == pytest.approx((c, c))


def test_round_footprint_reaches_its_radius_every_way():
    fp = Footprint.from_dict({'radius': 0.08})
    assert fp.is_disc and fp.radius == pytest.approx(0.08) and fp.width == pytest.approx(0.16)
    for th in (0.0, 0.7, 2.0):
        assert fp.reach(th, 0.6, 0.8) == pytest.approx(0.08)
    g = CoverageGrid(L, res=0.005)
    g.stamp(1.5, 1.5, 0.4, fp)
    assert g.fraction() * L * L == pytest.approx(math.pi * 0.08 ** 2, rel=0.03)
    with pytest.raises(WorldError):
        Footprint.from_dict({'radius': 0.08, 'front': 0.1})


# --- coverage grid -------------------------------------------------------------------------------

def test_stamp_area_matches_the_rectangle():
    g = CoverageGrid(L, res=0.005)
    g.stamp(1.5, 1.5, 0.3, FP)
    area = (FP.front + FP.back) * 2 * FP.half_width
    assert g.fraction() * L * L == pytest.approx(area, rel=0.03)


def test_stamp_path_sweeps_a_band_and_reports_time():
    g = CoverageGrid(L, res=0.01)
    frac = g.stamp_path([(0.5, 1.5, 0.0), (2.5, 1.5, 0.0)], FP, times=[0.0, 10.0])
    band = (2.0 + FP.front + FP.back) * FP.width
    assert frac[-1] * L * L == pytest.approx(band, rel=0.03)
    assert g.time_to(frac[-1] * 0.5) == pytest.approx(10.0)


# --- behaviours ----------------------------------------------------------------------------------

class Fixed(Behavior):
    def __init__(self, name, out):
        self.name, self.out, self.suppressed_count = name, out, 0

    def update(self, s, bb):
        return self.out

    def suppressed(self, s, bb):
        self.suppressed_count += 1


def test_arbiter_highest_firing_layer_wins_and_suppresses_below():
    top, mid, low = Fixed('top', None), Fixed('mid', (0.1, 0.2)), Fixed('low', (0.3, 0.0))
    arb = Arbiter([top, mid, low])
    assert arb.step(state()) == (0.1, 0.2) and arb.active == 'mid'
    assert low.suppressed_count == 1 and top.suppressed_count == 0
    mid.out = None
    assert arb.step(state()) == (0.3, 0.0) and arb.active == 'low'


def test_escape_fires_past_the_edge_turns_inward_and_releases():
    p = BehaviorParams()
    esc = EscapeFence(L, FP, p, Gains(min_w=1.1, max_w=1.6, k_w=1.26))
    bb = {}
    assert esc.update(state(x=0.2, theta=math.pi), bb) is None          # body 14 cm inside
    v, w = esc.update(state(x=0.02, theta=math.pi), bb)                  # front 8 cm past
    assert esc.active and v == 0.0 and w != 0.0 and bb['escapes'] == 1
    v, w = esc.update(state(x=0.02, theta=0.0), bb)                      # now facing east
    assert v > 0.0
    assert esc.update(state(x=0.2, theta=0.0), bb) is None and not esc.active
    assert bb['bounced'] and bb['escape_normal'] == (1.0, 0.0)


def test_escape_k_makes_the_fence_uncertainty_aware():
    p = dataclasses.replace(BehaviorParams(), escape_k=2.0)
    esc = EscapeFence(L, FP, p, Gains())
    # body 1 cm inside the edge: fine when certain, an escape when sigma is 5 cm
    assert esc.update(state(x=0.07, std=(0.005, 0.005, 0.01)), {}) is None
    assert esc.update(state(x=0.07, std=(0.05, 0.05, 0.01)), {}) is not None


def test_relocalize_waits_for_turns_confirms_then_searches_when_lost():
    p = BehaviorParams()
    g = Gains(min_w=1.1, search_turn_time=0.3, search_look_time=1.0)
    r = Relocalize(p, g)
    shaky = state(std=(0.03, 0.03, 0.5))
    assert r.update(shaky, {'turning': True}) is None               # never interrupts a turn
    bb = {}
    assert r.update(shaky, bb) == (0.0, 0.0) and r.mode == 'confirm'
    for _ in range(40):
        r.update(dataclasses.replace(shaky, t=1.0), bb)
    assert r.mode is None and r.update(shaky, bb) is None           # gave up until next turn
    lost = state(std=(0.2, 0.2, 0.1))
    turned = 0
    for _ in range(60):
        v, w = r.update(lost, bb)
        turned += w != 0.0
    assert r.mode == 'search' and turned > 0 and bb['relocalizations'] == 1
    assert r.update(state(std=(0.03, 0.03, 0.05)), bb) is None      # a fix ends it


def test_halt_latches_on_done_lost_and_breach():
    p = BehaviorParams()
    h = Halt(L, FP, p)
    assert h.update(state(), {}) is None
    assert h.update(state(), {'mission_done': True}) == (0.0, 0.0) and h.reason == 'done'
    assert Halt(L, FP, p).update(state(since_fix=99.0), {}) == (0.0, 0.0)
    h = Halt(L, FP, p)
    for _ in range(p.guard_cycles):
        out = h.update(state(x=-0.1), {})
    assert out == (0.0, 0.0) and 'past the arena edge' in h.reason


def run_tracker(legs, start, p=None, steps=4000, dt=0.05, veer=0.03):
    """Ideal-sensing unicycle driven by a LegTracker; returns the trajectory."""
    p = p or BehaviorParams()
    tr = LegTracker(legs, p, Gains(min_w=1.1, max_w=1.6, k_w=1.26, heading_tolerance=0.08))
    x, y, th = start
    out = []
    for _ in range(steps):
        if tr.done:
            break
        v, w = tr.update(x, y, th)
        w = w + veer * v      # a robot that pulls left
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th = wrap_angle(th + w * dt)
        out.append((x, y, th))
    return tr, out


def test_tracker_converges_onto_the_lane_line():
    legs = [Leg('lane', (0.3, 1.0), (2.7, 1.0), 0)]
    tr, path = run_tracker(legs, (0.3, 1.08, 0.0))      # starts 8 cm off the line
    assert tr.done
    late = [abs(y - 1.0) for x, y, _ in path if x > 1.0]
    assert max(late) < 0.01


def test_edge_legs_shift_inward_with_pose_uncertainty():
    _, cfg, plan = make()
    p = BehaviorParams(edge_k_sigma=1.0)
    k = next(i for i, g in enumerate(plan.legs) if g.kind == 'edge' and g.length > 1.0)
    leg = plan.legs[k]                      # along the south wall, driving east
    tr = LegTracker(plan.legs, p, Gains(), L, cfg.wall_margin)
    tr.index, tr.turning = k, False
    mid = ((leg.a[0] + leg.b[0]) / 2, leg.a[1])
    v, w = tr.update(*mid, 0.0, np.diag([1e-4, 1e-4, 1e-4]))
    assert tr.edge_offset == 0.0 and abs(w) < 1e-6           # sure of itself: stays on the line
    v, w = tr.update(*mid, 0.0, np.diag([1e-4, 0.09 ** 2, 1e-4]))
    assert tr.edge_offset == pytest.approx(0.09 - cfg.wall_margin)
    assert w > 0.0                                            # steers left, away from the wall


def test_tracker_turns_in_place_at_lane_ends_and_finishes_all_legs():
    _, _, plan = make()
    legs = plan.legs[:40]
    tr, path = run_tracker(legs, plan.start, steps=40000)
    assert tr.done
    end = legs[-1].b
    assert math.hypot(path[-1][0] - end[0], path[-1][1] - end[1]) < 0.05


# --- end to end ----------------------------------------------------------------------------------

def test_simulated_lawnmower_run_docks_with_high_coverage():
    world, cfg = load_coverage(os.path.join(CONFIG, 'hw5_world.yaml'))
    params = load_params(os.path.join(CONFIG, 'hw5.yaml'))
    plan = plan_coverage(world, cfg)
    res = simulate(world, plan, params, 'lawnmower', seed=3)
    m = sim_metrics(world, cfg, plan, res)
    assert res['completed'] and res['halt_reason'] == 'done'
    assert m['coverage'] > 0.91
    assert m['lane_p95'] < cfg.cross_track
    assert m['min_gap'] > -0.04          # never as far as the HW3 walls


def test_bounce_baseline_runs_and_escapes():
    world, cfg = load_coverage(os.path.join(CONFIG, 'hw5_world.yaml'))
    cfg = dataclasses.replace(cfg, bounce_time=120.0)
    params = load_params(os.path.join(CONFIG, 'hw5.yaml'))
    plan = plan_coverage(world, cfg)
    res = simulate(world, plan, params, 'bounce', seed=1)
    assert res['completed']
    assert res['blackboard'].get('escapes', 0) >= 3


def test_build_arbiter_order():
    _, _, plan = make()
    arb = build_arbiter(plan, BehaviorParams())
    assert [b.name for b in arb.layers] == ['halt', 'escape', 'relocalize', 'dock', 'cover']
