"""
Coverage scoring on an occupancy grid (no ROS dependencies).

A cell is covered once the robot's footprint rectangle has been over its centre. Trajectories
are interpolated so that consecutive stamps are at most max_step apart and max_turn apart in
heading, so a sparse log still sweeps a continuous band.
"""

import math

import numpy as np


class CoverageGrid:
    def __init__(self, size, res=0.01):
        self.size = float(size)
        self.n = int(round(self.size / res))
        self.res = self.size / self.n
        self.covered = np.zeros((self.n, self.n), dtype=bool)   # [row = y, col = x]
        self.first_time = np.full((self.n, self.n), np.nan)     # s at which each cell was covered
        self.centres = (np.arange(self.n) + 0.5) * self.res

    @property
    def cell_area(self):
        return self.res * self.res

    def fraction(self):
        return float(self.covered.mean())

    def stamp(self, x, y, theta, fp, t=math.nan, shrink=0.0):
        """Mark the cells under the footprint at (x, y, theta). shrink narrows it on each side."""
        r = fp.radius
        i0 = max(0, int((x - r) / self.res))
        i1 = min(self.n, int((x + r) / self.res) + 2)
        j0 = max(0, int((y - r) / self.res))
        j1 = min(self.n, int((y + r) / self.res) + 2)
        if i0 >= i1 or j0 >= j1:
            return 0
        dx = self.centres[i0:i1][None, :] - x
        dy = self.centres[j0:j1][:, None] - y
        c, s = math.cos(theta), math.sin(theta)
        u = c * dx + s * dy
        v = -s * dx + c * dy
        half = fp.half_width - shrink
        if fp.is_disc:
            mask = u * u + v * v <= half * half
        else:
            mask = (u <= fp.front) & (u >= -fp.back) & (np.abs(v) <= half)
        block = self.covered[j0:j1, i0:i1]
        new = mask & ~block
        count = int(new.sum())
        if count:
            block |= mask
            self.first_time[j0:j1, i0:i1][new] = t
        return count

    def stamp_path(self, poses, fp, times=None, max_step=0.01, max_turn=0.05, shrink=0.0):
        """Stamp a pose sequence, interpolated. Returns the covered fraction after each pose."""
        out = np.zeros(len(poses))
        covered = int(self.covered.sum())
        total = self.n * self.n
        prev = None
        for k, (x, y, th) in enumerate(poses):
            t = times[k] if times is not None else math.nan
            if prev is None:
                covered += self.stamp(x, y, th, fp, t, shrink)
            else:
                px, py, pth = prev
                dth = math.atan2(math.sin(th - pth), math.cos(th - pth))
                dist = math.hypot(x - px, y - py)
                steps = max(1, int(math.ceil(max(dist / max_step, abs(dth) / max_turn))))
                for q in range(1, steps + 1):
                    a = q / steps
                    covered += self.stamp(px + (x - px) * a, py + (y - py) * a, pth + dth * a,
                                          fp, t, shrink)
            prev = (x, y, th)
            out[k] = covered / total
        return out

    def holes(self, min_area=0.0004, border=0.0):
        """
        Uncovered connected regions: [(area m^2, cx, cy)], largest first.

        With border > 0, only regions that do not reach within border of the arena edge: holes
        left between lanes, not the margin band the plan never meant to sweep.
        """
        try:
            from scipy import ndimage
        except ImportError:
            return []
        labels, n = ndimage.label(~self.covered)
        if n == 0:
            return []
        skip = set()
        if border > 0.0:
            k = int(math.ceil(border / self.res))
            band = np.zeros_like(self.covered)
            band[:k, :] = band[-k:, :] = band[:, :k] = band[:, -k:] = True
            skip = set(np.unique(labels[band & (labels > 0)]).tolist())
        idx = np.arange(1, n + 1)
        counts = ndimage.sum(np.ones_like(labels), labels, idx)
        com = ndimage.center_of_mass(np.ones_like(labels), labels, idx)
        out = []
        for label, cnt, (cy, cx) in zip(idx, counts, com):
            area = float(cnt) * self.cell_area
            if area >= min_area and int(label) not in skip:
                out.append((area, (cx + 0.5) * self.res, (cy + 0.5) * self.res))
        return sorted(out, reverse=True)

    def interior_holes(self, border, min_area=0.0004):
        """Holes that do not touch the band within border of the edge (gaps between lanes)."""
        return self.holes(min_area, border)

    def time_to(self, fraction):
        """Seconds until the covered fraction first reached fraction (nan if never)."""
        t = self.first_time[self.covered]
        if t.size == 0 or np.all(np.isnan(t)):
            return math.nan
        t = np.sort(t[~np.isnan(t)])
        k = int(math.ceil(fraction * self.n * self.n)) - 1
        return float(t[k]) if 0 <= k < t.size else math.nan


def coverage_curve(grid, times, fractions, step=5.0):
    """Down-sample (t, fraction) to one row per step seconds, for tables and plots."""
    rows, nxt = [], 0.0
    for t, f in zip(times, fractions):
        if t >= nxt:
            rows.append((float(t), float(f)))
            nxt = t + step
    if len(times):
        rows.append((float(times[-1]), float(fractions[-1])))
    return rows
