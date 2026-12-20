"""
HW5 coverage: plan, simulate and evaluate runs (no ROS needed).

  ros2 run robot_control hw5 plan [--world FILE] [--out DIR]
        plan the edge pass + lanes; writes plan.json, waypoints_hw5.txt and plan.png
  ros2 run robot_control hw5 sim [lawnmower|bounce] [--seed N] [--speed V]
        drive the plan with the node's behaviour layers + EKF against a miscalibrated robot and
        a camera with the RubikPi's sighting rate; writes a run folder and evaluates it
  ros2 run robot_control hw5 compare [--seed N]      lawnmower vs bounce, same robot and seed
  ros2 run robot_control hw5 speeds [--speeds ...] [--seeds N]   cruise speed sweep (sim)
  ros2 run robot_control hw5 eval [RUN]              coverage, layers, fence, lane error, plots
  ros2 run robot_control hw5 list                    runs in <workspace>/hw5_logs

RUN is a run folder, a unique part of its name, or 'latest' (default).
"""

import argparse
import csv
import glob
import json
import math
import os
import random
import shutil
import sys
import time

import numpy as np

from robot_control import hw3_paths
from robot_control.behaviors import BehaviorParams, build_arbiter, State
from robot_control.coverage_map import CoverageGrid
from robot_control.coverage_planner import (
    body_gaps, load_coverage, plan_coverage, plan_min_body_gap, plan_poses)
from robot_control.hw4_tool import _pyplot, load_params, pick, sense
from robot_control.localization import NoiseParams, PoseEKF
from robot_control.path_tools import write_waypoints
from robot_control.waypoint_controller import (
    body_to_wheel_cmds, Gains, wheel_cmds_to_body, wrap_angle)

LAYER_COLORS = {'cover': '#2f6db5', 'dock': '#3f8f3f', 'relocalize': '#e08a00',
                'escape': '#c8371e', 'halt': '#111111', 'idle': '#9a9a9a'}
LOG_COLUMNS = ['t', 'x', 'y', 'theta', 'std_x', 'std_y', 'std_theta', 'layer', 'leg', 'v', 'w']


# --- paths ---------------------------------------------------------------------------------------

def config_dir():
    return hw3_paths.config_dir()


def default_world_file():
    return os.path.realpath(os.path.join(config_dir(), 'hw5_world.yaml'))


def default_params_file():
    return os.path.realpath(os.path.join(config_dir(), 'hw5.yaml'))


def logs_dir():
    d = os.environ.get('HW5_LOG_DIR') or os.path.join(hw3_paths.workspace_root(), 'hw5_logs')
    d = os.path.expanduser(d)
    os.makedirs(d, exist_ok=True)
    marker = os.path.join(d, 'COLCON_IGNORE')
    if not os.path.exists(marker):
        open(marker, 'w').close()
    return d


def run_name(strategy, tag='', sim=False):
    name = ('sim_' if sim else '') + f'{strategy}_{time.strftime("%Y-%m-%d_%H-%M-%S")}'
    return name + (f'_{tag}' if tag else '')


def all_runs():
    runs = [d for d in glob.glob(os.path.join(logs_dir(), '*'))
            if os.path.isfile(os.path.join(d, 'coverage_log.csv'))]
    return sorted(runs, key=os.path.getmtime)


def resolve_run(spec):
    if spec and os.path.isdir(os.path.expanduser(spec)):
        return os.path.abspath(os.path.expanduser(spec))
    runs = all_runs()
    if not runs:
        raise FileNotFoundError(f'no runs in {logs_dir()}')
    if spec in (None, '', 'latest'):
        return runs[-1]
    matches = [d for d in runs if spec in os.path.basename(d)]
    if len(matches) != 1:
        raise FileNotFoundError(f'{spec!r} matches {len(matches)} runs in {logs_dir()}')
    return matches[0]


# --- planning ------------------------------------------------------------------------------------

def plan_summary(world, plan, params):
    """Lengths, time estimate and the nominal / guaranteed / ceiling coverage of a plan."""
    cfg = plan.cfg
    bp = pick(BehaviorParams, params)
    gains = pick(Gains, params)
    L = world.size
    poses = plan_poses(plan)
    nominal = CoverageGrid(L)
    nominal.stamp_path(poses, cfg.footprint)
    # Every lane and edge run off its line by up to cross_track: a body narrower by that much
    # on each side is still certain to have swept these cells (the Claim 1 lower bound)
    bound = CoverageGrid(L)
    bound.stamp_path(poses, cfg.footprint, shrink=cfg.cross_track)
    dock_dist = math.hypot(plan.dock[0] - plan.legs[-1].b[0], plan.dock[1] - plan.legs[-1].b[1])
    w_turn = 0.5 * (gains.min_w + gains.max_w)
    t = plan.estimate_time(bp.cruise_v, w_turn, bp.turn_threshold) + dock_dist / bp.cruise_v
    return {
        'lanes': len(plan.lanes), 'spacing_m': plan.spacing,
        'max_spacing_m': cfg.max_spacing, 'overlap_m': 2 * cfg.half_tool - plan.spacing,
        'tool_width_m': 2 * cfg.half_tool, 'cross_track_m': cfg.cross_track,
        'wall_margin_m': cfg.wall_margin, 'robot_radius_m': cfg.footprint.radius,
        'insets': plan.insets,
        'length_m': plan.length(), 'edge_length_m': plan.length({'edge'}),
        'lane_length_m': plan.length({'lane'}), 'dock_length_m': dock_dist,
        'cruise_v': bp.cruise_v, 'time_estimate_s': t,
        'min_body_gap_m': plan_min_body_gap(plan),
        'coverage_nominal': nominal.fraction(), 'coverage_guaranteed': bound.fraction(),
        'coverage_ceiling': (L - 2 * cfg.wall_margin) ** 2 / L ** 2,
        'holes_nominal': len(nominal.interior_holes(cfg.footprint.radius + cfg.wall_margin)),
    }


def write_plan(world, plan, params, out_dir, plot=True, title='HW5 coverage plan'):
    os.makedirs(out_dir, exist_ok=True)
    summary = plan_summary(world, plan, params)
    wp = os.path.join(out_dir, 'waypoints_hw5.txt')
    write_waypoints(wp, plan.waypoints(), [
        f'HW5 coverage plan from {world.source}',
        'world frame; theta nan = pass-through (for the record: roomba_node follows the legs)',
        f'{summary["lanes"]} lanes, spacing {summary["spacing_m"]:.3f} m, '
        f'{summary["length_m"]:.1f} m, est. {summary["time_estimate_s"]:.0f} s'])
    plan.save_json(os.path.join(out_dir, 'plan.json'), {'summary': summary})
    png = None
    if plot:
        png = os.path.join(out_dir, 'plan.png')
        if not plot_plan(world, plan, summary, png, title):
            png = None
    return wp, summary, png


def format_plan_summary(s):
    return (f'{s["lanes"]} lanes at {100 * s["spacing_m"]:.1f} cm '
            f'(max {100 * s["max_spacing_m"]:.1f} cm, overlap {100 * s["overlap_m"]:.1f} cm of a '
            f'{100 * s["tool_width_m"]:.1f} cm chassis), path {s["length_m"]:.1f} m '
            f'(edge {s["edge_length_m"]:.1f}, lanes {s["lane_length_m"]:.1f}), '
            f'est. {s["time_estimate_s"] / 60:.1f} min at {s["cruise_v"]:.2f} m/s\n'
            f'coverage: nominal {100 * s["coverage_nominal"]:.1f}%, guaranteed (+-'
            f'{100 * s["cross_track_m"]:.1f} cm lane error) {100 * s["coverage_guaranteed"]:.1f}%,'
            f' ceiling for a {100 * s["wall_margin_m"]:.0f} cm wall margin '
            f'{100 * s["coverage_ceiling"]:.1f}%; min body-wall gap on the plan '
            f'{100 * s["min_body_gap_m"]:.1f} cm')


def cmd_plan(args):
    world, cfg = load_coverage(args.world)
    params = load_params(args.params)
    plan = plan_coverage(world, cfg)
    out = os.path.expanduser(args.out) if args.out else os.path.join(logs_dir(), 'plans')
    wp, summary, png = write_plan(world, plan, params, out, plot=not args.no_plot)
    print(f'{wp}' + (f'\n{png}' if png else ''))
    print(format_plan_summary(summary))
    return 0


# --- simulation ----------------------------------------------------------------------------------

def simulate(world, plan, params, strategy=None, seed=0, cruise_v=None, dt=0.05,
             camera_period=0.2, p_detect=0.35, p_detect_turning=0.05, half_fov=0.6,
             min_range=0.35, v_scale=1.04, w_scale=0.94, veer=0.03,
             place_std=(0.01, 0.01, 0.02), outlier_prob=0.01, log_every=2):
    """
    Run the HW5 controller (behaviors.Arbiter) and the EKF against a simulated robot.

    The robot drives 4% too far, turns 6% too little and veers; it is placed with a small
    error. The camera takes a frame every camera_period s; each tag in view (+-half_fov from
    a camera camera_x ahead of the turning point, at least min_range away, at most
    max_tag_range) is detected with probability p_detect, or p_detect_turning while turning
    (motion blur). With the defaults that is about 1-2 accepted sightings per second, as in
    the HW4 robot logs. Returns a dict of time series.
    """
    rng = random.Random(seed)
    gains = pick(Gains, params)
    bp = pick(BehaviorParams, params)
    bp.seed = seed
    if cruise_v is not None:
        bp.cruise_v = cruise_v
        bp.approach_v = min(bp.approach_v, cruise_v)
    noise = pick(NoiseParams, params)
    spu = float(params.get('speed_per_unit', 1.26))
    base = float(params.get('wheel_base', 0.68))
    max_cmd = float(params.get('max_wheel_cmd', 0.5))
    min_cmd = float(params.get('min_wheel_cmd', 0.15))
    max_range = float(params.get('max_tag_range', 3.2))
    cam_x = float(params.get('camera_x', 0.1))
    start_delay = float(params.get('start_delay', 5.0))
    arbiter = build_arbiter(plan, bp, gains, strategy)
    cover = arbiter.layer('cover')

    ekf = PoseEKF(*world.start, noise=noise)
    true = [world.start[i] + rng.gauss(0, place_std[i]) for i in range(3)]
    v = w = 0.0
    last_fix = 0.0
    next_camera = 0.0
    rows, truth = [], []
    accepted = rejected = 0
    t, k = 0.0, 0
    max_time = start_delay + bp.max_run_time + 5.0
    while t < max_time:
        tv = v * v_scale * (1 + rng.gauss(0, 0.02))
        tw = w * w_scale + veer * v + rng.gauss(0, 0.02) * abs(w)
        h = true[2] + tw * dt / 2.0
        true = [true[0] + tv * math.cos(h) * dt, true[1] + tv * math.sin(h) * dt,
                wrap_angle(true[2] + tw * dt)]
        ekf.predict(v, w, dt, stamp=t)

        if t >= next_camera:
            next_camera = t + camera_period
            cam = (true[0] + cam_x * math.cos(true[2]), true[1] + cam_x * math.sin(true[2]),
                   true[2])
            pd = p_detect if abs(w) < 0.3 else p_detect_turning
            for tag in sorted(world.landmarks, key=str):
                lm = world.landmarks[tag]
                if sense(cam, lm, half_fov, max_range, math.radians(65)) is None:
                    continue
                if math.hypot(lm[0] - cam[0], lm[1] - cam[1]) < min_range:
                    continue
                if rng.random() > pd:
                    continue
                r, b, o = sense(true, lm, math.pi, 99.0, math.pi)
                if rng.random() < outlier_prob:
                    z = (r * rng.uniform(0.6, 1.4), b + rng.uniform(-0.3, 0.3),
                         o + rng.uniform(-1.0, 1.0))
                else:
                    z = (r + rng.gauss(0, 0.01 + 0.02 * r), b + rng.gauss(0, 0.015),
                         o + rng.gauss(0, 0.1))
                ok, _ = ekf.correct(z, lm, stamp=t)
                if ok:
                    accepted += 1
                    last_fix = t
                else:
                    rejected += 1

        x, y, th = ekf.pose
        cv = cw = 0.0
        layer = 'wait'
        if t >= start_delay:
            s = State(t - start_delay, dt, x, y, th, ekf.sigma.copy(),
                      t - max(last_fix, start_delay))
            cv, cw = arbiter.step(s)
            layer = arbiter.active
            if arbiter.halted:
                rows.append([t - start_delay, x, y, th, *ekf.std, layer, cover.leg_index, 0.0,
                             0.0])
                truth.append([t - start_delay, *true])
                break
        if k % log_every == 0 and t >= start_delay:
            rows.append([t - start_delay, x, y, th, *ekf.std, layer, cover.leg_index, cv, cw])
            truth.append([t - start_delay, *true])
        left, right = body_to_wheel_cmds(cv, cw, spu, base, max_cmd)
        largest = max(abs(left), abs(right))
        if 1e-6 < largest < min_cmd:
            left *= min_cmd / largest
            right *= min_cmd / largest
        v, w = wheel_cmds_to_body(left, right, spu, base)
        t += dt
        k += 1
    halt = arbiter.layer('halt').reason
    return {'rows': rows, 'truth': truth, 'halt_reason': halt, 'completed': halt == 'done',
            'time': rows[-1][0] if rows else 0.0, 'accepted': accepted, 'rejected': rejected,
            'blackboard': {k: v for k, v in arbiter.bb.items() if isinstance(v, (int, float))},
            'time_in': dict(arbiter.time_in), 'cruise_v': bp.cruise_v,
            'lane_cross_est': {int(a): b for a, b in cover.tracker.max_cross.items()}}


def write_sim_run(run_dir, world, plan, result, params_file, strategy, seed):
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'coverage_log.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(LOG_COLUMNS)
        for r in result['rows']:
            wr.writerow([f'{v:.4f}' if isinstance(v, float) else v for v in r])
    with open(os.path.join(run_dir, 'truth.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['t', 'x', 'y', 'theta'])
        for r in result['truth']:
            wr.writerow([f'{v:.4f}' for v in r])
    shutil.copy(world.source, os.path.join(run_dir, 'world.yaml'))
    if params_file and os.path.exists(params_file):
        shutil.copy(params_file, os.path.join(run_dir, 'params.yaml'))
    plan.save_json(os.path.join(run_dir, 'plan.json'))
    with open(os.path.join(run_dir, 'run_info.json'), 'w') as f:
        json.dump({'simulated': True, 'seed': seed, 'strategy': strategy,
                   'started': time.strftime('%Y-%m-%d %H:%M:%S'),
                   'completed': result['completed'], 'halt_reason': result['halt_reason'],
                   'cruise_v': result['cruise_v'], 'initial_pose': list(world.start),
                   'tags_accepted': result['accepted'], 'tags_rejected': result['rejected'],
                   'blackboard': result['blackboard'], 'time_in': result['time_in']},
                  f, indent=1)


def cmd_sim(args):
    world, cfg = load_coverage(args.world)
    params = load_params(args.params)
    strategy = args.strategy or cfg.strategy
    plan = plan_coverage(world, cfg)
    tag = f'seed{args.seed}' + (f'_v{args.speed:.2f}' if args.speed else '')
    run_dir = os.path.join(logs_dir(), run_name(strategy, tag, sim=True))
    result = simulate(world, plan, params, strategy, seed=args.seed, cruise_v=args.speed)
    write_sim_run(run_dir, world, plan, result, args.params, strategy, args.seed)
    print(f'Simulated {strategy}: {result["time"]:.0f} s, halt: {result["halt_reason"]}, tag '
          f'sightings {result["accepted"]} accepted / {result["rejected"]} rejected '
          f'({result["accepted"] / max(result["time"], 1):.2f}/s)\nrun folder: {run_dir}')
    return 0 if evaluate(run_dir, plot=not args.no_plot) else 1


def sim_metrics(world, cfg, plan, result):
    """Coverage and errors of a simulated run from the TRUE trajectory (no files)."""
    truth = np.array(result['truth'])
    rows = result['rows']
    grid = CoverageGrid(world.size)
    frac = grid.stamp_path([tuple(r[1:4]) for r in truth], cfg.footprint, times=truth[:, 0])
    cross = true_lane_errors(plan, rows, truth)
    gaps = [min(body_gaps(world.size, cfg.footprint, *p))[0] for p in truth[:, 1:4]]
    return {'time': result['time'], 'coverage': float(frac[-1]) if len(frac) else 0.0,
            't90': grid.time_to(0.90), 't95': grid.time_to(0.95),
            'lane_p95': float(np.percentile(cross, 95)) if cross else math.nan,
            'lane_max': float(max(cross)) if cross else math.nan,
            'min_gap': float(min(gaps)), 'completed': result['completed'],
            'relocs': result['blackboard'].get('relocalizations', 0),
            'escapes': result['blackboard'].get('escapes', 0)}


def true_lane_errors(plan, rows, truth):
    """|cross-track| of the true pose from the lane being driven, per logged cover sample."""
    out = []
    for r, tr in zip(rows, truth):
        if r[7] != 'cover' or not (0 <= r[8] < len(plan.legs)):
            continue
        leg = plan.legs[int(r[8])]
        if leg.kind != 'lane' or leg.length < 1e-6:
            continue
        ux, uy = (leg.b[0] - leg.a[0]) / leg.length, (leg.b[1] - leg.a[1]) / leg.length
        rx, ry = tr[1] - leg.a[0], tr[2] - leg.a[1]
        along = rx * ux + ry * uy
        if 0.15 < along < leg.length - 0.15:  # skip the turn-in transients at the lane ends
            out.append(abs(ux * ry - uy * rx))
    return out


def cmd_speeds(args):
    world, cfg = load_coverage(args.world)
    params = load_params(args.params)
    plan = plan_coverage(world, cfg)
    print(f'{"v m/s":>6s} {"time min":>9s} {"cover %":>8s} {"min %":>6s} {"t95 min":>8s} '
          f'{"lane p95 cm":>12s} {"lane max cm":>12s} {"min gap cm":>11s} {"relocs":>7s} '
          f'{"done":>5s}')
    table = []
    for v in args.speeds:
        ms = [sim_metrics(world, cfg, plan,
                          simulate(world, plan, params, 'lawnmower', seed=s, cruise_v=v))
              for s in range(args.seeds)]

        def mean(key):
            vals = [m[key] for m in ms if not math.isnan(m[key])]
            return sum(vals) / len(vals) if vals else math.nan
        row = {'v': v, 'time': mean('time'), 'coverage': mean('coverage'),
               'coverage_min': min(m['coverage'] for m in ms), 't95': mean('t95'),
               'lane_p95': mean('lane_p95'), 'lane_max': max(m['lane_max'] for m in ms),
               'min_gap': min(m['min_gap'] for m in ms), 'relocs': mean('relocs'),
               'done': sum(m['completed'] for m in ms)}
        table.append(row)
        print(f'{v:6.2f} {row["time"] / 60:9.2f} {100 * row["coverage"]:8.2f} '
              f'{100 * row["coverage_min"]:6.2f} {row["t95"] / 60:8.2f} '
              f'{100 * row["lane_p95"]:12.1f} {100 * row["lane_max"]:12.1f} '
              f'{100 * row["min_gap"]:11.1f} {row["relocs"]:7.1f} '
              f'{row["done"]:>3d}/{args.seeds}', flush=True)
    out = os.path.join(logs_dir(), 'speed_sweep.json')
    with open(out, 'w') as f:
        json.dump({'seeds': args.seeds, 'rows': table}, f, indent=1)
    print(f'\n{out}')
    return 0


def cmd_compare(args):
    world, cfg = load_coverage(args.world)
    params = load_params(args.params)
    plan = plan_coverage(world, cfg)
    curves = {}
    for strategy in ('lawnmower', 'bounce'):
        res = simulate(world, plan, params, strategy, seed=args.seed, cruise_v=args.speed)
        truth = np.array(res['truth'])
        grid = CoverageGrid(world.size)
        frac = grid.stamp_path([tuple(r[1:4]) for r in truth], cfg.footprint, times=truth[:, 0])
        curves[strategy] = (truth[:, 0], frac, grid)
        print(f'{strategy:10s} {res["time"] / 60:5.1f} min, true coverage '
              f'{100 * frac[-1]:.1f}%, t90 {grid.time_to(0.9) / 60:.1f} min, t95 '
              f'{grid.time_to(0.95) / 60:.1f} min, escapes '
              f'{res["blackboard"].get("escapes", 0)}')
    png = os.path.join(logs_dir(), f'compare_seed{args.seed}.png')
    plt = _pyplot()
    if plt:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
        ax = axes[0]
        styles = {'lawnmower': ('#c8371e', '-'), 'bounce': ('#2f6db5', '--')}
        for name, (t, f, _) in curves.items():
            ax.plot(t / 60, 100 * f, color=styles[name][0], ls=styles[name][1], lw=2,
                    label=name)
        ax.axhline(100 * (world.size - 2 * cfg.wall_margin) ** 2 / world.size ** 2, color='#888',
                   ls=':', lw=1.2, label='ceiling for the wall margin')
        ax.set_xlabel('time (min)')
        ax.set_ylabel('true coverage of the arena (%)')
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
        ax.legend(loc='lower right')
        for ax, name in zip(axes[1:], curves):
            draw_coverage(ax, world, curves[name][2], f'{name}: covered cells (true)')
        fig.tight_layout()
        fig.savefig(png, dpi=130)
        plt.close(fig)
        print(png)
    return 0


# --- evaluation ----------------------------------------------------------------------------------

def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def evaluate(run_dir, quiet=False, plot=True):
    """Score a run folder (robot or sim). Writes eval/summary.json, results.md and PNGs."""
    world_file = os.path.join(run_dir, 'world.yaml')
    world, cfg = load_coverage(world_file)
    info = {}
    if os.path.exists(os.path.join(run_dir, 'run_info.json')):
        with open(os.path.join(run_dir, 'run_info.json')) as f:
            info = json.load(f)
    strategy = info.get('strategy', cfg.strategy)
    plan = plan_coverage(world, cfg)
    rows = read_csv(os.path.join(run_dir, 'coverage_log.csv'))
    if not rows:
        print(f'{run_dir}: no coverage_log.csv rows', file=sys.stderr)
        return False
    T = np.array([float(r['t']) for r in rows])
    P = np.array([[float(r['x']), float(r['y']), float(r['theta'])] for r in rows])
    S = np.array([[float(r['std_x']), float(r['std_y']), float(r['std_theta'])] for r in rows])
    layers = [r['layer'] for r in rows]
    legs = [int(r['leg']) for r in rows]
    moving = [i for i, lay in enumerate(layers) if lay not in ('wait',)]
    est = CoverageGrid(world.size)
    est_frac = est.stamp_path([tuple(P[i]) for i in moving], cfg.footprint, times=T[moving])
    truth = read_csv(os.path.join(run_dir, 'truth.csv'))
    tru = None
    if truth:
        TT = np.array([[float(r['t']), float(r['x']), float(r['y']), float(r['theta'])]
                       for r in truth])
        tru = CoverageGrid(world.size)
        tru_frac = tru.stamp_path([tuple(r[1:4]) for r in TT], cfg.footprint, times=TT[:, 0])
    params = load_params(os.path.join(run_dir, 'params.yaml'))
    ps = plan_summary(world, plan, params)
    meas = read_csv(os.path.join(run_dir, 'measurements.csv'))
    if meas and info.get('tags_accepted') is None:
        info['tags_accepted'] = sum(r['accepted'] == '1' for r in meas)
        info['tags_rejected'] = len(meas) - info['tags_accepted']

    def lane_cross(points):
        out = []
        for i in range(len(points)):
            if layers[i] != 'cover' or not (0 <= legs[i] < len(plan.legs)):
                continue
            leg = plan.legs[legs[i]]
            if leg.kind != 'lane':
                continue
            ux, uy = (leg.b[0] - leg.a[0]) / leg.length, (leg.b[1] - leg.a[1]) / leg.length
            rx, ry = points[i][0] - leg.a[0], points[i][1] - leg.a[1]
            along = rx * ux + ry * uy
            if 0.15 < along < leg.length - 0.15:
                out.append(abs(ux * ry - uy * rx))
        return out

    cross_est = lane_cross(P)
    gaps_est = [min(body_gaps(world.size, cfg.footprint, *p))[0] for p in P[moving]]
    dt = np.diff(T, append=T[-1])
    time_in = {}
    for lay, d in zip(layers, dt):
        time_in[lay] = time_in.get(lay, 0.0) + float(d)
    inset = cfg.footprint.radius + cfg.wall_margin
    summary = {
        'run': os.path.basename(run_dir), 'simulated': bool(info.get('simulated', False)),
        'strategy': strategy, 'completed': info.get('completed'),
        'halt_reason': info.get('halt_reason'), 'time_s': float(T[-1]),
        'coverage_est': est.fraction(), 't90_est_s': est.time_to(0.9),
        't95_est_s': est.time_to(0.95),
        'interior_holes_est': [list(h) for h in est.interior_holes(inset)[:10]],
        'lane_cross_est_p50_m': float(np.percentile(cross_est, 50)) if cross_est else None,
        'lane_cross_est_p95_m': float(np.percentile(cross_est, 95)) if cross_est else None,
        'min_body_gap_est_m': float(min(gaps_est)) if gaps_est else None,
        'max_pos_std_m': float(np.max(S[:, :2])), 'median_pos_std_m': float(np.median(S[:, :2])),
        'time_in_layer_s': time_in,
        'escapes': info.get('blackboard', {}).get('escapes', 0),
        'relocalizations': info.get('blackboard', {}).get('relocalizations', 0),
        'tags_accepted': info.get('tags_accepted'), 'tags_rejected': info.get('tags_rejected'),
        'plan': ps,
    }
    if tru is not None:
        cross_true = lane_cross([tuple(r[1:4]) for r in TT])
        gaps_true = [min(body_gaps(world.size, cfg.footprint, *r[1:4]))[0] for r in TT]
        summary.update({
            'coverage_true': tru.fraction(), 't90_true_s': tru.time_to(0.9),
            't95_true_s': tru.time_to(0.95),
            'interior_holes_true': [list(h) for h in tru.interior_holes(inset)[:10]],
            'lane_cross_true_p95_m': float(np.percentile(cross_true, 95)) if cross_true else None,
            'min_body_gap_true_m': float(min(gaps_true)),
            'final_error_m': float(math.hypot(P[-1, 0] - TT[-1, 1], P[-1, 1] - TT[-1, 2]))})
    out = os.path.join(run_dir, 'eval')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1, default=float)
    md = results_markdown(summary)
    with open(os.path.join(out, 'results.md'), 'w') as f:
        f.write(md)
    if not quiet:
        print(md)
    if plot:
        plt = _pyplot()
        if plt:
            fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
            draw_run(axes[0], world, plan, P, layers, TT[:, 1:3] if tru is not None else None)
            draw_coverage(axes[1], world, tru if tru is not None else est,
                          'covered cells (' + ('true' if tru is not None else 'estimated') + ')')
            ax = axes[2]
            ax.plot(T[moving] / 60, 100 * est_frac, color='#c8371e', lw=2, label='estimated')
            if tru is not None:
                ax.plot(TT[:, 0] / 60, 100 * tru_frac, color='#111', lw=1.5, ls='--',
                        label='true (sim)')
            ax.axhline(100 * ps['coverage_ceiling'], color='#888', ls=':', label='ceiling')
            ax.axhline(100 * ps['coverage_guaranteed'], color='#2f6db5', ls='-.', lw=1,
                       label='guaranteed bound')
            ax.set_ylim(0, 100)
            ax.set_xlabel('time (min)')
            ax.set_ylabel('coverage of the arena (%)')
            ax.grid(alpha=0.3)
            ax.legend(loc='lower right')
            ax.set_title('coverage over time')
            fig.suptitle(f'{summary["run"]}: {strategy}', fontsize=11)
            fig.tight_layout()
            fig.savefig(os.path.join(out, 'eval.png'), dpi=130)
            plt.close(fig)
            if not quiet:
                print(f'plots: {os.path.join(out, "eval.png")}')
    return True


def results_markdown(s):
    def pct(v):
        return '-' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{100 * v:.1f}%'

    def cm(v):
        return '-' if v is None else f'{100 * v:.1f} cm'

    def mins(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return '-'
        return f'{v / 60:.1f} min'
    p = s['plan']
    lines = [f'# {s["run"]} ({s["strategy"]}{", simulated" if s["simulated"] else ""})', '',
             '| metric | value |', '|---|---|',
             f'| run time | {mins(s["time_s"])} (plan estimate {mins(p["time_estimate_s"])}) |',
             f'| ended by | {s["halt_reason"]} |',
             f'| coverage, estimated trajectory | {pct(s["coverage_est"])} |']
    if 'coverage_true' in s:
        lines.append(f'| coverage, true trajectory | {pct(s["coverage_true"])} |')
    lines += [f'| plan: nominal / guaranteed / ceiling | {pct(p["coverage_nominal"])} / '
              f'{pct(p["coverage_guaranteed"])} / {pct(p["coverage_ceiling"])} |',
              f'| time to 90% / 95% (est.) | {mins(s["t90_est_s"])} / {mins(s["t95_est_s"])} |',
              f'| lane cross-track p50 / p95 (est.) | {cm(s["lane_cross_est_p50_m"])} / '
              f'{cm(s["lane_cross_est_p95_m"])} |']
    if 'lane_cross_true_p95_m' in s:
        lines.append(f'| lane cross-track p95 (true) | {cm(s["lane_cross_true_p95_m"])} |')
    lines += [f'| min body-to-edge gap (est.) | {cm(s["min_body_gap_est_m"])} |']
    if 'min_body_gap_true_m' in s:
        lines.append(f'| min body-to-edge gap (true) | {cm(s["min_body_gap_true_m"])} |')
    lines += [f'| interior holes (est.) | {len(s["interior_holes_est"])} |',
              f'| escapes / relocalizations | {s["escapes"]} / {s["relocalizations"]} |',
              f'| position std median / max | {cm(s["median_pos_std_m"])} / '
              f'{cm(s["max_pos_std_m"])} |',
              '| time per layer | ' + ', '.join(
                  f'{k} {v:.0f} s' for k, v in sorted(s['time_in_layer_s'].items())) + ' |']
    return '\n'.join(lines) + '\n'


def cmd_eval(args):
    run = resolve_run(args.run)
    return 0 if evaluate(run, quiet=args.quiet, plot=not args.no_plot) else 1


def cmd_list(args):
    for d in all_runs():
        s = os.path.join(d, 'eval', 'summary.json')
        extra = ''
        if os.path.exists(s):
            with open(s) as f:
                j = json.load(f)
            extra = (f'  coverage {100 * j.get("coverage_true", j["coverage_est"]):.1f}%  '
                     f'{j["time_s"] / 60:.1f} min')
        print(os.path.basename(d) + extra)
    return 0


# --- plots ---------------------------------------------------------------------------------------

def draw_arena(ax, world, cfg):
    from matplotlib.patches import Rectangle
    L = world.size
    ax.add_patch(Rectangle((0, 0), L, L, fill=False, lw=2, color='#111'))
    m = cfg.wall_margin
    ax.add_patch(Rectangle((m, m), L - 2 * m, L - 2 * m, fill=False, lw=1, ls='--',
                           color='#c8371e'))
    for tag, (x, y, yaw) in world.landmarks.items():
        ax.plot([x - 0.0865 * math.sin(yaw), x + 0.0865 * math.sin(yaw)],
                [y + 0.0865 * math.cos(yaw), y - 0.0865 * math.cos(yaw)], color='#111', lw=4)
        ax.annotate(str(tag), (x + 0.12 * math.cos(yaw), y + 0.12 * math.sin(yaw)),
                    fontsize=7, ha='center', va='center')
    ax.set_xlim(-0.2, L + 0.2)
    ax.set_ylim(-0.2, L + 0.2)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')


def plot_plan(world, plan, summary, png, title):
    plt = _pyplot()
    if not plt:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
    ax = axes[0]
    draw_arena(ax, world, plan.cfg)
    for leg in plan.legs:
        col = {'edge': '#7a4fb5', 'lane': '#c8371e', 'link': '#888'}[leg.kind]
        ax.plot([leg.a[0], leg.b[0]], [leg.a[1], leg.b[1]], color=col, lw=1)
    ax.plot(*plan.start[:2], 'o', color='#3f8f3f', ms=8, label='start')
    ax.plot(*plan.dock[:2], 's', color='#111', ms=6, mfc='none', label='dock')
    ax.set_title(f'{summary["lanes"]} lanes at {100 * summary["spacing_m"]:.1f} cm, '
                 f'{summary["length_m"]:.0f} m')
    ax.legend(loc='upper right', fontsize=8)
    grid = CoverageGrid(world.size)
    grid.stamp_path(plan_poses(plan), plan.cfg.footprint, shrink=plan.cfg.cross_track)
    draw_coverage(axes[1], world, grid,
                  f'guaranteed with +-{100 * plan.cfg.cross_track:.0f} cm lane error: '
                  f'{100 * grid.fraction():.1f}%')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return True


def draw_coverage(ax, world, grid, title):
    from matplotlib.colors import ListedColormap
    L = world.size
    img = np.where(grid.covered, grid.first_time, np.nan)
    if np.all(np.isnan(img)):
        img = np.where(grid.covered, 1.0, np.nan)
    tmax = float(np.nanmax(img)) / 60.0 if np.any(~np.isnan(img)) else 1.0
    # start the scale below zero so the first cells covered are still visibly blue
    ax.imshow(img / 60.0, origin='lower', extent=(0, L, 0, L), cmap='Blues', alpha=0.9,
              vmin=-0.35 * tmax, vmax=tmax)
    holes = np.where(grid.covered, np.nan, 1.0)
    ax.imshow(holes, origin='lower', extent=(0, L, 0, L),
              cmap=ListedColormap(['#c8371e']), alpha=0.85)
    ax.plot([0, L, L, 0, 0], [0, 0, L, L, 0], color='#111', lw=2)
    ax.set_xlim(-0.05, L + 0.05)
    ax.set_ylim(-0.05, L + 0.05)
    ax.set_aspect('equal')
    ax.set_title(f'{title}: {100 * grid.fraction():.1f}% (red = missed)', fontsize=10)


def draw_run(ax, world, plan, P, layers, truth_xy=None):
    draw_arena(ax, world, plan.cfg)
    for leg in plan.legs:
        ax.plot([leg.a[0], leg.b[0]], [leg.a[1], leg.b[1]], color='#bbb', lw=0.6)
    if truth_xy is not None:
        ax.plot(truth_xy[:, 0], truth_xy[:, 1], color='#111', lw=0.7, ls='--', alpha=0.6,
                label='true (sim)')
    start = 0
    for i in range(1, len(P) + 1):
        if i == len(P) or layers[i] != layers[start]:
            seg = P[max(0, start - 1):i]
            ax.plot(seg[:, 0], seg[:, 1], color=LAYER_COLORS.get(layers[start], '#999'), lw=1.4)
            start = i
    for name, col in LAYER_COLORS.items():
        if name in layers:
            ax.plot([], [], color=col, lw=2, label=name)
    ax.legend(loc='upper right', fontsize=7)
    ax.set_title('estimated trajectory by controlling layer', fontsize=10)


# --- main ----------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(prog='hw5', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p):
        p.add_argument('--world', default=default_world_file())
        p.add_argument('--params', default=default_params_file())
        p.add_argument('--no-plot', action='store_true')

    p = sub.add_parser('plan')
    common(p)
    p.add_argument('--out', default='')
    p.set_defaults(func=cmd_plan)
    p = sub.add_parser('sim')
    common(p)
    p.add_argument('strategy', nargs='?', choices=['lawnmower', 'bounce'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--speed', type=float, default=None, help='cruise speed override (m/s)')
    p.set_defaults(func=cmd_sim)
    p = sub.add_parser('compare')
    common(p)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--speed', type=float, default=None)
    p.set_defaults(func=cmd_compare)
    p = sub.add_parser('speeds')
    common(p)
    p.add_argument('--speeds', type=float, nargs='+', default=[0.2, 0.25, 0.3, 0.35])
    p.add_argument('--seeds', type=int, default=5)
    p.set_defaults(func=cmd_speeds)
    p = sub.add_parser('eval')
    p.add_argument('run', nargs='?', default='latest')
    p.add_argument('--quiet', action='store_true')
    p.add_argument('--no-plot', action='store_true')
    p.set_defaults(func=cmd_eval)
    p = sub.add_parser('list')
    p.set_defaults(func=cmd_list)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
