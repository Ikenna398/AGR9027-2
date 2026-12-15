"""AGR9027 Task A: drive from A to the target line without hitting obstacles.

Simulator : keep this file as task_a_obstacle_avoidance/student_control.py and
            run `python simulator_task_a.py` (it calls robot_control each frame).
Trilobot  : `python3 student_control.py --goal 2.0` (metres from A to the line).

HOW IT WORKS (each control cycle)
  1. Dead reckoning: position and heading come from the motor commands and
     how long each ran. That is how the robot accounts for its detours: it
     always knows how far it is from the A-B line and where the goal is.
  2. Camera: red obstacles are found in the image; touching ones are split.
     Each gives a bearing and an apparent size (size = radius / distance).
  3. Map: every obstacle is tracked over many frames. Its position and radius
     are fitted to all its views: bearings from different places (parallax),
     growth as the robot approaches, and ultrasound echoes when it is dead
     ahead. A new obstacle must appear in 3 frames before the robot reacts,
     and anything beyond the line or far off the route is ignored, so the
     robot is not distracted.
  4. Plan: A* finds a route to the target line on a 5 cm grid, keeping robot
     radius + margin away from every obstacle. While an obstacle's distance is
     still uncertain it is drawn as a capsule along its line of sight, covering
     every place it could be.
  5. Drive: the robot follows the route; if the ultrasound ever sees something
     too close in front, it backs off and re-plans.
  6. Count: a detour lasts while an obstacle blocks the straight line to B.
     Obstacles and detours are counted and timed; a report prints at the end.

LIGHTS  cyan start | green straight for goal | yellow detour | blue scanning
        red backing off | white stopped at the line
"""

import argparse
import heapq
import math
import time

import cv2
import numpy as np

# Real Trilobot calibration: run --calibrate drive and --calibrate turn
ROBOT_MAX_SPEED = 0.35   # wheel speed (m/s) at motor command 1.0
ROBOT_WHEEL_BASE = 0.16  # effective distance between the wheels (m)
ROBOT_LEFT_TRIM = 1.0    # lower this if the robot curves right on a straight
ROBOT_RIGHT_TRIM = 1.0   # lower this if the robot curves left on a straight

RED, YELLOW, GREEN = (255, 0, 0), (255, 160, 0), (0, 255, 0)
BLUE, CYAN, WHITE, BLACK = (0, 0, 255), (0, 255, 255), (255, 255, 255), (0, 0, 0)

HSV_RANGES = {   # OpenCV hue runs 0-180
    "RED": [((0, 100, 70), (10, 255, 255)), ((170, 100, 70), (180, 255, 255))],
    "YELLOW": [((20, 100, 100), (35, 255, 255))],
    "GREEN": [((40, 70, 50), (85, 255, 255))],
    "BLUE": [((100, 120, 50), (130, 255, 255))],
    "BLACK": [((0, 0, 0), (180, 255, 60))],
    "WHITE": [((0, 0, 190), (180, 40, 255))],
}


class Settings:
    """Every tunable number. The defaults suit the simulator."""

    def __init__(self, **changes):
        # route
        self.goal_m = 5.2            # distance from A to the target line
        self.goal_zone_m = 0.5       # simulator success circle round B (0 = none)
        self.corridor_m = 1.7        # how far either side of the A-B line we may go
        # motion
        self.max_speed = 0.35        # wheel speed (m/s) at command 1.0
        self.wheel_base = 0.16
        self.left_trim = 1.0
        self.right_trim = 1.0
        self.sim_timing = True       # see Odometry.move
        self.cruise, self.slow, self.turn = 0.7, 0.4, 0.45   # motor commands
        self.robot_r = 0.12          # robot radius (m)
        self.margin = 0.06           # clearance kept from every obstacle (m)
        # ultrasound
        self.sonar_offset = 0.0      # sensor ahead of the axle (m)
        self.sonar_cone_deg = 5.0    # half-width of the beam
        self.guard_m = 0.05          # back off if an echo is this close to the body
        # camera
        self.camera = "sim"          # "sim" projection or "pinhole" lens
        self.hfov_deg = 70.0
        self.camera_offset = 0.0     # camera ahead of the axle (m)
        self.obstacle_colour = "RED"
        self.pixel_sigma = 0.5       # size noise (pixels)
        self.bearing_sigma_deg = 0.3
        self.r_min, self.r_max = 0.10, 0.30   # plausible obstacle radii (m)
        self.r_guess = 0.12          # first guess for a new obstacle: small, so close (cautious)
        # target line (real robot)
        self.detect_line = False
        self.line_colour = "BLACK"
        self.line_row = 0.90         # image row of the line with the robot on it
        self.verbose = True
        self.__dict__.update(changes)


def robot_settings(**changes):
    """Settings for the real Trilobot."""
    values = dict(goal_m=2.0, goal_zone_m=0.0, corridor_m=1.0, sim_timing=False,
                  max_speed=ROBOT_MAX_SPEED, wheel_base=ROBOT_WHEEL_BASE,
                  left_trim=ROBOT_LEFT_TRIM, right_trim=ROBOT_RIGHT_TRIM,
                  cruise=0.5, slow=0.35, margin=0.10,
                  sonar_offset=0.07, sonar_cone_deg=12.0, guard_m=0.08,
                  camera="pinhole", hfov_deg=62.2, camera_offset=0.06,
                  pixel_sigma=1.5, bearing_sigma_deg=1.0, r_min=0.05, r_max=0.40,
                  detect_line=True)
    values.update(changes)
    return Settings(**values)


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, low, high):
    return max(low, min(high, value))


# =============================================================================
# Dead reckoning
# =============================================================================
class Odometry:
    """Position (x towards the line, y to the left) and heading, relative to A."""

    def __init__(self, s):
        self.s = s
        self.x = self.y = self.th = 0.0
        self.distance = 0.0
        self.turned = 0.0

    def move(self, left, right, dt):
        """Add one motor command held for dt seconds. The simulator applies a
        command over the frame time it has just measured, so there we add the
        NEW command; a real robot ran the PREVIOUS command since the last cycle."""
        s = self.s
        v = 0.5 * (left + right) * s.max_speed
        w = (right - left) * s.max_speed / s.wheel_base
        heading = self.th + (w * dt if s.sim_timing else 0.5 * w * dt)
        self.x += v * math.cos(heading) * dt
        self.y += v * math.sin(heading) * dt
        self.th = wrap(self.th + w * dt)
        self.distance += abs(v) * dt
        self.turned += abs(w) * dt


# =============================================================================
# Camera
# =============================================================================
def colour_mask(image, colour):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for low, high in HSV_RANGES[colour]:
        mask |= cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
    return mask


def split_humps(profile):
    """Touching obstacles merge into one blob, but each makes its own hump in
    the blob's height profile. Returns (first column, last column, peak column)
    for each hump, cutting at the dips between them."""
    n = len(profile)
    peaks = []
    i = 0
    while i < n:                                   # local maxima (a plateau counts once)
        j = i
        while j + 1 < n and profile[j + 1] == profile[i]:
            j += 1
        left = profile[i - 1] if i > 0 else -1
        right = profile[j + 1] if j + 1 < n else -1
        if profile[i] >= 2 and profile[i] > left and profile[i] > right:
            if peaks and profile[peaks[-1][1]:i + 1].min() >= 0.85 * min(profile[peaks[-1][0]], profile[i]):
                if profile[i] > profile[peaks[-1][0]]:
                    peaks[-1] = (i, j)             # no real dip: same obstacle
            else:
                peaks.append((i, j))
        i = j + 1
    humps, start = [], 0
    for index, (p0, p1) in enumerate(peaks):
        end = n - 1
        if index + 1 < len(peaks):
            end = p1 + int(np.argmin(profile[p1:peaks[index + 1][0] + 1]))
        humps.append((start, end, (p0 + p1) / 2))
        start = end + 1
    return humps


class Blob:
    def __init__(self, bearing, k, a_px, cut_off):
        self.bearing = bearing   # radians, positive = to the robot's left
        self.k = k               # obstacle radius / distance (from apparent size)
        self.a_px = a_px         # apparent radius in pixels
        self.cut_off = cut_off   # partly outside the image: size and centre unreliable


def find_obstacles(image, s):
    height, width = image.shape[:2]
    half_fov = math.radians(s.hfov_deg) / 2
    focal = (width / 2) / math.tan(half_fov)
    centre_row = int(height * 0.65)              # simulator draws obstacles on this row
    count, labels, stats, _ = cv2.connectedComponentsWithStats(colour_mask(image, s.obstacle_colour))
    blobs = []
    for i in range(1, count):
        x0, y0, bw, bh, area = (int(v) for v in stats[i])
        if area < 6:
            continue
        comp = labels[y0:y0 + bh, x0:x0 + bw] == i
        top = np.argmax(comp, axis=0)
        if s.camera == "sim":    # circles on one row: height above it = apparent radius
            profile = np.where(comp.any(axis=0), centre_row - (y0 + top) + 0.5, 0.0)
        else:                    # real objects: height of each column
            profile = comp.sum(axis=0).astype(float)
        for c0, c1, peak in split_humps(profile):
            if s.camera == "sim":
                a = float(profile[int(peak)])
                u = x0 + peak
                cut_off = x0 + peak in (0, width - 1) or y0 + top[int(peak)] == 0
                bearing = -(u - (width - 1) / 2) / (width / 2) * half_fov   # linear in the simulator
                k = a / focal
            else:
                a = (c1 - c0 + 1) / 2
                u = x0 + (c0 + c1) / 2
                cut_off = x0 + c0 == 0 or x0 + c1 == width - 1 or a > 0.4 * width
                bearing = -math.atan((u - (width - 1) / 2) / focal)
                k = math.sin(math.atan(a / focal))
            if a >= 2:
                blobs.append(Blob(bearing, k, a, cut_off))
    return blobs


def find_line(image, s):
    """Target line: the widest thin band of the line colour in the lower half.
    A line is fitted through it, so it is found at an angle too. Returns the
    row (0 top, 1 bottom) where it crosses the image centre, or None."""
    height, width = image.shape[:2]
    top = height // 2
    mask = cv2.morphologyEx(colour_mask(image[top:], s.line_colour), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    best, best_width = None, 0
    for i in range(1, n):
        bw, area = int(stats[i][2]), int(stats[i][4])
        if bw < 0.6 * width or bw <= best_width:
            continue
        ys, xs = np.nonzero(labels == i)
        vx, vy, px, py = cv2.fitLine(np.column_stack([xs, ys]).astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        spread = np.std((xs - px) * vy - (ys - py) * vx)   # a band hugs its line; outlines do not
        if abs(vx) < 0.7 or spread > max(2.0, 0.6 * area / bw):
            continue
        best, best_width = (py + ((width - 1) / 2 - px) * vy / vx + top) / height, bw
    return best


# =============================================================================
# Obstacle tracking: fit each obstacle to all of its views
# =============================================================================
class Track:
    """One obstacle: position (x, y) and radius r, fitted by robust least
    squares to every stored view. A view from one place fixes only the
    direction; views from other places (parallax), the obstacle growing as the
    robot approaches, and ultrasound echoes fix the distance."""

    MAX_VIEWS = 80

    def __init__(self, s, focal):
        self.s = s
        self.k_sigma = s.pixel_sigma / focal
        self.views = []          # camera: (camera x, camera y, world bearing, k)
        self.echoes = []         # ultrasound: (sensor x, sensor y, heading, distance to surface)
        self.x = self.y = 0.0
        self.r = s.r_guess
        self.cov = np.diag([1.0, 1.0, 0.01])    # uncertainty of (x, y, r)
        self.sigma = 1.0                         # position uncertainty (m)
        self.hits = 0
        self.last_seen = 0.0
        self.last_view = self.last_echo = None
        self.seen_bearing, self.seen_t = 0.0, None
        self.number = None       # set when the obstacle is confirmed

    @property
    def confirmed(self):
        return self.hits >= 3

    def view_point(self):
        rows = self.views[-20:] or [(self.x, self.y)]
        return sum(r[0] for r in rows) / len(rows), sum(r[1] for r in rows) / len(rows)

    def add_view(self, cx, cy, bearing, k):
        if not self.views and not self.echoes:   # first guess: small, so close (cautious)
            d = self.s.r_guess / k
            self.x, self.y, self.r = cx + d * math.cos(bearing), cy + d * math.sin(bearing), self.s.r_guess
        self.views.append((cx, cy, bearing, k))
        if len(self.views) > self.MAX_VIEWS:
            del self.views[10]                   # keep the oldest (long baseline) and the newest

    def residuals(self, p, views=None):
        """Errors of every measurement in units of its noise, and their slopes."""
        s = self.s
        X, Y, r = p
        res, jac = [], []
        for rows, kind in ((np.array(views if views is not None else self.views, float).reshape(-1, 4), "camera"),
                           (np.array(self.echoes if views is None else [], float).reshape(-1, 4), "echo")):
            if not len(rows):
                continue
            dx, dy = X - rows[:, 0], Y - rows[:, 1]
            d2 = np.maximum(dx * dx + dy * dy, 1e-4)
            d = np.sqrt(d2)
            zero = np.zeros_like(d)
            angle = np.arctan2(dy, dx) - rows[:, 2]
            angle = np.arctan2(np.sin(angle), np.cos(angle))
            if kind == "camera":
                sb, sk = math.radians(s.bearing_sigma_deg), self.k_sigma
                res += [angle / sb, (r / d - rows[:, 3]) / sk]
                jac += [np.stack([-dy / d2, dx / d2, zero], 1) / sb,
                        np.stack([-r * dx / (d2 * d), -r * dy / (d2 * d), 1 / d], 1) / sk]
            else:
                ss, sa = 0.02, math.radians(s.sonar_cone_deg) * 0.6
                res += [(d - r - rows[:, 3]) / ss, angle / sa]
                jac += [np.stack([dx / d, dy / d, -np.ones_like(d)], 1) / ss,
                        np.stack([-dy / d2, dx / d2, zero], 1) / sa]
        # weak pull towards a small radius (the cautious guess)
        res.append(np.array([(r - s.r_guess) / 0.15]))
        jac.append(np.array([[0.0, 0.0, 1 / 0.15]]))
        return np.concatenate(res), np.concatenate(jac)

    def solve(self):
        """Robust Gauss-Newton (Levenberg-Marquardt) fit. Big errors are
        down-weighted, so one wrong match cannot spoil the fit."""
        def cost(res):
            a = np.abs(res)
            return float(np.sum(np.where(a <= 2.5, 0.5 * a * a, 2.5 * a - 3.125)))
        p = np.array([self.x, self.y, self.r])
        res, jac = self.residuals(p)
        best, damping = cost(res), 1e-3
        for _ in range(5):
            w = np.minimum(1.0, 2.5 / np.maximum(np.abs(res), 1e-9))
            hessian = jac.T @ (jac * w[:, None])
            try:
                step = -np.linalg.solve(hessian + damping * np.diag(np.diag(hessian)) + 1e-9 * np.eye(3),
                                        (jac * w[:, None]).T @ res)
            except np.linalg.LinAlgError:
                break
            step *= min(1.0, 0.5 / max(1e-9, math.hypot(step[0], step[1])))   # at most 0.5 m
            trial = p + step
            trial[2] = clamp(trial[2], self.s.r_min, self.s.r_max)
            t_res, t_jac = self.residuals(trial)
            if cost(t_res) <= best:
                p, res, jac, best = trial, t_res, t_jac, cost(t_res)
                damping = max(damping * 0.3, 1e-6)
                if np.abs(step).max() < 1e-4:
                    break
            else:
                damping *= 10
        self.x, self.y, self.r = (float(v) for v in p)
        try:
            cov = np.linalg.inv(jac.T @ jac)
        except np.linalg.LinAlgError:
            return
        # if the views disagree more than sensor noise allows, trust the fit less
        chi2 = float(np.sum(np.minimum(res ** 2, 100.0))) / max(1, len(res) - 3)
        self.cov = cov * max(1.0, chi2)
        self.sigma = min(5.0, math.sqrt(max(0.0, self.cov[0, 0] + self.cov[1, 1])))

    def fits(self, other):
        """True if the other track's views agree with this estimate: same obstacle."""
        if not other.views:
            return False
        res, _ = self.residuals(np.array([self.x, self.y, self.r]), other.views)
        n = len(other.views)
        return bool(np.percentile(np.abs(res[:n]), 90) < 5 and np.percentile(np.abs(res[n:2 * n]), 90) < 5)

    def heal(self):
        """If many views no longer fit (the track was fed views of a neighbouring
        obstacle for a while), keep only the most recent views and refit."""
        if len(self.views) < 15:
            return
        res, _ = self.residuals(np.array([self.x, self.y, self.r]), self.views)
        n = len(self.views)
        if ((np.abs(res[:n]) > 4) | (np.abs(res[n:2 * n]) > 4)).mean() > 0.3:
            self.views, self.echoes = self.views[-10:], self.echoes[-5:]
            self.solve()

    def footprint(self):
        """Where the obstacle could be, as (x, y, radius) discs. While its distance
        is uncertain it is smeared along its line of sight (near-and-small or
        far-and-large look the same), clipped to plausible sizes."""
        s = self.s
        values, vectors = np.linalg.eigh(self.cov[:2, :2])
        extent = min(1.0, 2.0 * math.sqrt(max(values[1], 0.0)))
        if extent < 0.04:
            return [(self.x, self.y, self.r)]
        ax, ay = float(vectors[0, 1]), float(vectors[1, 1])
        vx, vy = self.view_point()
        d0 = max(0.1, math.hypot(self.x - vx, self.y - vy))
        if (self.x - vx) * ax + (self.y - vy) * ay < 0:
            ax, ay = -ax, -ay                    # point the axis away from the camera
        k = self.r / d0
        lo, hi = max(-extent, s.r_min / k - d0), min(extent, s.r_max / k - d0)
        if hi <= lo:
            return [(self.x, self.y, self.r)]
        steps = max(2, int((hi - lo) / 0.05))
        return [(self.x + t * ax, self.y + t * ay, max(s.r_min, k * (d0 + t)))
                for t in (lo + (hi - lo) * i / steps for i in range(steps + 1))]


class EchoPoint:
    """Something the ultrasound found that the camera did not explain."""

    def __init__(self, x, y, now):
        self.x, self.y, self.r = x, y, 0.06
        self.hits, self.last_seen = 1, now
        self.number = None

    @property
    def confirmed(self):
        return self.hits >= 2

    def footprint(self):
        return [(self.x, self.y, self.r)]


class ObstacleMap:
    def __init__(self, s, focal):
        self.s = s
        self.focal = focal
        self.tracks = []
        self.points = []
        self.count = 0           # obstacles confirmed so far (the running count)
        self.changed = True
        self.announcements = []

    def obstacles(self):
        return [t for t in self.tracks if t.confirmed] + [p for p in self.points if p.confirmed]

    def near_route(self, x, y):
        return -0.9 < x < self.s.goal_m + 0.4 and abs(y) < self.s.corridor_m + 0.4

    def update_camera(self, blobs, cx, cy, th, now):
        s = self.s
        # 1. match blobs to tracks: bearing must agree, and size once the track is pinned down
        pairs = []
        for i, blob in enumerate(blobs):
            for t in self.tracks:
                d = math.hypot(t.x - cx, t.y - cy)
                if d < 0.05:
                    continue
                gap = abs(wrap(th + blob.bearing - math.atan2(t.y - cy, t.x - cx)))
                gate = math.radians(2) + 0.25 * math.atan(blob.a_px / self.focal) + min(math.radians(10), 2 * t.sigma / d)
                size = 0.0 if blob.cut_off else abs(math.log(blob.k * d / t.r))
                if gap < gate and size < (0.35 if t.sigma < 0.3 else 1.0):
                    pairs.append((gap / gate + size, i, t))
        used_blobs, used_tracks = set(), set()
        for _, i, t in sorted(pairs, key=lambda p: p[0]):
            if i not in used_blobs and id(t) not in used_tracks:
                used_blobs.add(i)
                used_tracks.add(id(t))
                self.observe(t, blobs[i], cx, cy, th, now)
        # 2. unmatched blobs start new tracks, unless they cannot be near the route
        for i, blob in enumerate(blobs):
            if i in used_blobs or blob.cut_off:
                continue
            ray = th + blob.bearing
            if not any(self.near_route(cx + d * math.cos(ray), cy + d * math.sin(ray))
                       for d in (s.r_min / blob.k, s.r_max / blob.k)):
                continue        # beyond the line or far off the route: ignore (not distracted)
            t = Track(s, self.focal)
            self.tracks.append(t)
            self.observe(t, blob, cx, cy, th, now)

    def observe(self, t, blob, cx, cy, th, now):
        t.hits += 1
        t.last_seen = now
        t.seen_bearing, t.seen_t = blob.bearing, now
        if t.confirmed and t.number is None:     # seen 3 times: count it
            self.count += 1
            t.number = self.count
            self.changed = True
            self.announcements.append(t)
        if blob.cut_off:
            return
        if t.last_view and math.hypot(cx - t.last_view[0], cy - t.last_view[1]) < 0.03:
            return              # one view per 3 cm of travel: repeats add confidence, not information
        if t.sigma < 0.1 and len(t.views) >= 15:
            # a pinned-down obstacle does not move: a view that disagrees is of
            # something else on the same line of sight, so ignore it
            d = math.hypot(t.x - cx, t.y - cy)
            if (abs(wrap(th + blob.bearing - math.atan2(t.y - cy, t.x - cx))) > max(math.radians(1.5), 4 * math.radians(self.s.bearing_sigma_deg))
                    or abs(math.log(blob.k * d / t.r)) > max(0.12, 4 * t.k_sigma / blob.k)):
                return
        t.last_view = (cx, cy)
        before = (t.x, t.y, t.r)
        t.add_view(cx, cy, th + blob.bearing, blob.k)
        t.solve()
        if len(t.views) % 10 == 0:
            t.heal()
        if abs(t.x - before[0]) + abs(t.y - before[1]) + abs(t.r - before[2]) > 0.02:
            self.changed = True

    def update_sonar(self, echo_cm, ox, oy, th, now):
        s = self.s
        if echo_cm is None or echo_cm > 120:
            return
        d = echo_cm / 100
        sx, sy = ox + s.sonar_offset * math.cos(th), oy + s.sonar_offset * math.sin(th)
        cone = math.radians(s.sonar_cone_deg)
        best = None
        for t in self.tracks:
            dist = math.hypot(t.x - sx, t.y - sy)
            if t.hits < 2 or dist < 1e-3:
                continue
            if t.sigma < 0.15:      # pinned down: the echo must match its predicted range
                ok = (abs(wrap(math.atan2(t.y - sy, t.x - sx) - th)) < cone + math.atan2(t.r, dist)
                      and abs(dist - t.r - d) < 0.08 + 2 * t.sigma)
            else:                   # distance unknown: only if the camera sees it dead ahead right now
                ok = t.seen_t == now and abs(t.seen_bearing) < cone and \
                    s.r_min * dist / t.r - s.r_max <= d <= s.r_max * dist / t.r
            if ok and (best is None or dist - t.r < best[1]):
                best = (t, dist - t.r)
        if best is not None:
            t = best[0]
            dead_ahead = t.sigma >= 0.15 or abs(wrap(math.atan2(t.y - sy, t.x - sx) - th)) < cone
            moved = t.last_echo is None or math.hypot(sx - t.last_echo[0], sy - t.last_echo[1]) > 0.015 \
                or abs(wrap(th - t.last_echo[2])) > math.radians(1)
            if dead_ahead and moved:
                t.last_echo = (sx, sy, th)
                t.echoes = (t.echoes + [(sx, sy, th, d)])[-40:]
                t.solve()
                self.changed = True
            return
        # not explained by the camera: a small ultrasound obstacle (walls beyond the route ignored)
        px, py = sx + (d + 0.06) * math.cos(th), sy + (d + 0.06) * math.sin(th)
        if px > s.goal_m + 0.25 or abs(py) > s.corridor_m + 0.3:
            return
        for p in self.points:
            if math.hypot(p.x - px, p.y - py) < 0.08:
                p.hits, p.last_seen = p.hits + 1, now
                if p.confirmed and p.number is None:
                    self.count += 1
                    p.number = self.count
                    self.changed = True
                return
        self.points.append(EchoPoint(px, py, now))

    def tidy(self, now):
        # forget sightings that never repeated (noise, reflections)
        self.tracks = [t for t in self.tracks if t.confirmed or now - t.last_seen < 0.6]
        self.points = [p for p in self.points if (p.confirmed or now - p.last_seen < 0.6) and
                       not any(t.confirmed and math.hypot(p.x - t.x, p.y - t.y) < t.r + 0.03 for t in self.tracks)]
        # merge two pinned-down tracks of one obstacle (only if the views agree)
        for a in list(self.tracks):
            for b in list(self.tracks):
                if a is b or a not in self.tracks or b not in self.tracks or max(a.sigma, b.sigma) > 0.25:
                    continue
                if math.hypot(a.x - b.x, a.y - b.y) > 0.6 * max(a.r, b.r) + 0.05 + 0.5 * max(a.sigma, b.sigma):
                    continue
                keep, gone = (a, b) if a.sigma <= b.sigma else (b, a)
                if keep.fits(gone):
                    keep.views = (keep.views + gone.views)[-Track.MAX_VIEWS:]
                    keep.echoes = (keep.echoes + gone.echoes)[-40:]
                    keep.hits += gone.hits
                    numbers = [n for n in (keep.number, gone.number) if n is not None]
                    if len(numbers) == 2:
                        self.count -= 1          # it was counted twice
                    keep.number = min(numbers) if numbers else None
                    keep.solve()
                    self.tracks.remove(gone)
                    self.changed = True


# =============================================================================
# Planner: A* on a 5 cm grid
# =============================================================================
class Planner:
    RES = 0.05
    BLOCKED = 50.0          # cost inside an obstacle's margin: used only to escape

    def __init__(self, s):
        self.s = s
        self.x0, self.y0 = -0.6, -s.corridor_m
        self.nx = int((s.goal_m + 0.6 - self.x0) / self.RES) + 1
        self.ny = int(2 * s.corridor_m / self.RES) + 1

    def cell(self, x, y):
        return (clamp(int(round((x - self.x0) / self.RES)), 0, self.nx - 1),
                clamp(int(round((y - self.y0) / self.RES)), 0, self.ny - 1))

    def plan(self, obstacles, x, y, margin, cautious):
        """Route from (x, y) to the target line as (x, y) points, or None.
        cautious=True smears uncertain obstacles along their line of sight."""
        s, res = self.s, self.RES
        blocked = np.zeros((self.ny, self.nx), np.uint8)
        for o in obstacles:
            discs = o.footprint() if cautious else [(o.x, o.y, o.r)]
            for dx_, dy_, r in discs:
                radius = (r + s.robot_r + margin) / res + 0.5
                centre = (int(round((dx_ - self.x0) / res * 16)), int(round((dy_ - self.y0) / res * 16)))
                cv2.circle(blocked, centre, int(math.ceil(radius * 16)), 1, -1, shift=4)
        clearance = cv2.distanceTransform(1 - blocked, cv2.DIST_L2, 3) * res
        cost = 1.0 + 2.0 * np.clip(1.0 - clearance / 0.15, 0.0, 1.0) ** 2   # keep off edges
        cost[blocked > 0] = self.BLOCKED
        cost = cost.ravel().tolist()
        goal_x = int(math.ceil((s.goal_m - self.x0) / res))
        centre_y, half = -self.y0 / res, 0.25 / res
        zone = (s.goal_zone_m - 0.1) / res if s.goal_zone_m else 0    # simulator: aim into B's circle

        def to_go(ix, iy):     # straight-line distance to the goal area, in cells
            if zone:
                return max(0.0, math.hypot(goal_x - ix, iy - centre_y) - zone)
            return math.hypot(max(0, goal_x - ix), max(0.0, abs(iy - centre_y) - half))
        sx, sy = self.cell(x, y)
        start = sy * self.nx + sx
        best = {start: 0.0}
        came_from = {start: -1}
        queue = [(0.0, start)]
        done = set()
        while queue:
            _, i = heapq.heappop(queue)
            if i in done:
                continue
            done.add(i)
            cx, cy = i % self.nx, i // self.nx
            if to_go(cx, cy) == 0 and (zone or cx >= goal_x):
                route = []
                while i >= 0:
                    route.append(i)
                    i = came_from[i]
                route.reverse()
                if any(cost[j] >= self.BLOCKED for j in route[6:]):
                    return None          # only possible through an obstacle (the first
                                         # 0.3 m may be an escape from a tight spot)
                return [(self.x0 + (j % self.nx) * res, self.y0 + (j // self.nx) * res) for j in route]
            for ddx, ddy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nx_, ny_ = cx + ddx, cy + ddy
                if 0 <= nx_ < self.nx and 0 <= ny_ < self.ny:
                    j = ny_ * self.nx + nx_
                    g = best[i] + math.hypot(ddx, ddy) * 0.5 * (cost[i] + cost[j])
                    if g < best.get(j, math.inf):
                        best[j], came_from[j] = g, i
                        heapq.heappush(queue, (g + to_go(nx_, ny_), j))
        return None


# =============================================================================
# The controller
# =============================================================================
class TaskA:
    def __init__(self, s):
        self.s = s
        self.odo = Odometry(s)
        self.focal = (320 / 2) / math.tan(math.radians(s.hfov_deg) / 2)
        self.map = ObstacleMap(s, self.focal)
        self.planner = Planner(s)
        self.state, self.state_t = "START", 0.0
        self.cmd, self.light = (0.0, 0.0), None
        self.t0 = self.t_prev = None
        self.echoes = []
        self.route, self.route_i, self.plan_t = None, 0, -9.0
        self.rotating = False
        self.scan_from, self.scans = 0.0, 0
        self.best_gap, self.best_gap_t = math.inf, 0.0
        self.detours, self.detour, self.clear_since = [], None, None
        self.blockers = set()
        self.line_seen, self.line_last = 0, 0.0
        self.finished = self.reported = False
        self.result = "stopped before the target line"
        self.last_status = -9.0

    def say(self, t, text):
        if self.s.verbose:
            print(f"[{t:5.1f}s] {text}")

    def set_state(self, state, t):
        if state != self.state and state != "DRIVE":
            self.say(t, state)
        self.state, self.state_t = state, t

    # ---- one control cycle ----
    def step(self, tbot, image, echo_cm, now):
        s, o = self.s, self.odo
        if self.t0 is None:
            self.t0 = self.t_prev = now
            self.send(tbot, 0.0, 0.0, CYAN)
            return
        dt = clamp(now - self.t_prev, 0.0, 0.5)
        self.t_prev = now
        t = now - self.t0
        if self.finished:
            tbot.stop()
            return
        if not s.sim_timing:
            o.move(*self.cmd, dt)

        # sensors: ultrasound median of 3 (one bad echo is ignored), camera tracks
        if echo_cm is not None and echo_cm > 0:
            self.echoes = (self.echoes + [echo_cm])[-3:]
        echo = float(np.median(self.echoes)) if self.echoes else None
        if image is not None:
            cx, cy = o.x + s.camera_offset * math.cos(o.th), o.y + s.camera_offset * math.sin(o.th)
            self.map.update_camera(find_obstacles(image, s), cx, cy, o.th, now)
        self.map.update_sonar(echo, o.x, o.y, o.th, now)
        self.map.tidy(now)
        for track in self.map.announcements:
            self.say(t, f"Obstacle {track.number} spotted near x={track.x:.2f} m, y={track.y:+.2f} m")
        self.map.announcements = []
        if s.detect_line and image is not None:
            row = find_line(image, s)
            if row is not None and o.x > 0.6 * s.goal_m:        # ignore lines seen too early
                self.line_seen, self.line_last = self.line_seen + 1, row
            elif self.line_seen >= 3 and self.line_last > 0.7:  # slid out under the robot
                self.line_last = 1.0
            else:
                self.line_seen = 0

        left, right, light = self.decide(echo, t)
        if self.finished:
            tbot.stop()
            self.set_light(tbot, WHITE)
            return
        self.send(tbot, left, right, light)
        if s.sim_timing:
            o.move(left, right, dt)
            if s.goal_zone_m and not self.reported and math.hypot(o.x - s.goal_m, o.y) < s.goal_zone_m + 0.04:
                self.result = "reached the goal zone at B"   # the simulator stops calling us now
                self.report(t)
        if t - self.last_status >= 2.0:
            self.last_status = t
            self.say(t, f"{self.state:6s} x={o.x:5.2f} y={o.y:+5.2f} heading {math.degrees(o.th):+4.0f} deg, "
                        f"{self.map.count} obstacles")

    def decide(self, echo, t):
        s, o = self.s, self.odo
        # finished?
        if self.line_seen >= 3 and self.line_last >= s.line_row:
            return self.finish("stopped at the target line (camera)", t)
        if o.x >= s.goal_m + (0.3 if s.detect_line else 0.0) and (not s.goal_zone_m or abs(o.y) < s.goal_zone_m - 0.05):
            return self.finish("stopped at the target line (odometry)", t)
        if t > 240:
            return self.finish("time limit reached", t)
        if self.state == "START":
            if t < 0.4:
                return 0.0, 0.0, CYAN
            self.set_state("DRIVE", t)
        self.count_detours(t)

        # ultrasound guard: something right in front of a moving robot
        if (self.state == "DRIVE" and echo is not None and sum(self.cmd) > 0.1
                and echo / 100 + s.sonar_offset < s.robot_r + s.guard_m):
            self.set_state("BACK", t)
        if self.state == "BACK":
            if t - self.state_t < 0.6:
                return -0.4, -0.4, RED
            self.route = None
            self.set_state("DRIVE", t)

        # scan: one slow turn on the spot to look around
        if self.state == "SCAN":
            if o.turned - self.scan_from < 2 * math.pi:
                return -0.3, 0.3, BLUE
            self.route, self.best_gap_t = None, t
            self.set_state("DRIVE", t)

        gap = math.hypot(s.goal_m - o.x, o.y)
        if gap < self.best_gap - 0.1:
            self.best_gap, self.best_gap_t = gap, t
        if t - self.best_gap_t > 12:            # no progress for 12 s
            return self.scan(t)

        # (re)plan: cautious capsules first; if that leaves no route (e.g. at the
        # start, when everything has been seen from one spot) use best estimates,
        # and driving that route gives the parallax that pins obstacles down
        if self.route is None or t - self.plan_t > 1.0 or (self.map.changed and t - self.plan_t > 0.3) \
                or self.route_blocked():
            obstacles = self.map.obstacles()
            for cautious, margin in ((True, s.margin), (False, s.margin), (False, 0.5 * s.margin), (False, 0.0)):
                self.route = self.planner.plan(obstacles, o.x, o.y, margin, cautious)
                if self.route:
                    break
            self.route_i, self.plan_t, self.map.changed = 0, t, False
            if not self.route:
                return self.scan(t)

        # follow the route through a point 0.3 m ahead
        ahead = self.route[self.route_i:self.route_i + 20]
        self.route_i += int(np.argmin([math.hypot(px - o.x, py - o.y) for px, py in ahead]))
        tx, ty = self.route[min(self.route_i + 6, len(self.route) - 1)]
        if self.route_i >= len(self.route) - 7 and len(self.route) > 1:
            (ax, ay), (bx, by) = self.route[-2], self.route[-1]   # carry on through the line
            step = math.hypot(bx - ax, by - ay) or 1.0
            tx, ty = bx + 0.5 * (bx - ax) / step, by + 0.5 * (by - ay) / step
        left, right = self.drive_to(tx, ty)
        return left, right, (YELLOW if self.detour else GREEN)

    def route_blocked(self):
        """Has a newly mapped obstacle landed on the route ahead?"""
        if not self.map.changed or not self.route:
            return False
        o = self.odo
        obstacles = self.map.obstacles()
        for px, py in self.route[self.route_i + 3:self.route_i + 30]:
            for b in obstacles:
                if math.hypot(b.x - px, b.y - py) < b.r + self.s.robot_r + 0.5 * self.s.margin:
                    return math.hypot(px - o.x, py - o.y) > 0.15
        return False

    def drive_to(self, tx, ty):
        """Turn on the spot for big heading errors, otherwise steer proportionally."""
        s, o = self.s, self.odo
        err = wrap(math.atan2(ty - o.y, tx - o.x) - o.th)
        if abs(err) > math.radians(40) or (self.rotating and abs(err) > math.radians(12)):
            self.rotating = True
            c = s.turn * clamp(abs(err) / math.radians(90), 0.6, 1.0)
            return (-c, c) if err > 0 else (c, -c)
        self.rotating = False
        near = any(math.hypot(b.x - o.x, b.y - o.y) < b.r + s.robot_r + s.margin + 0.15 for b in self.map.obstacles())
        v = (s.slow if near or self.line_seen else s.cruise) * max(0.4, math.cos(err))
        turn = clamp(2.5 * err * s.wheel_base / (2 * s.max_speed), -0.45, 0.45)
        return v - turn, v + turn

    def scan(self, t):
        self.scans += 1
        if self.scans > 3:
            return self.finish("no safe route found", t)
        self.scan_from, self.best_gap_t = self.odo.turned, t
        self.set_state("SCAN", t)
        return -0.3, 0.3, BLUE

    # ---- detour accounting ----
    def count_detours(self, t):
        """A detour lasts while a mapped obstacle blocks the straight line to B."""
        s, o = self.s, self.odo
        vx, vy = s.goal_m - o.x, -o.y
        length2 = vx * vx + vy * vy or 1e-9
        blocking = set()
        for b in self.map.obstacles():
            f = clamp(((b.x - o.x) * vx + (b.y - o.y) * vy) / length2, 0, 1)
            if math.hypot(b.x - o.x - f * vx, b.y - o.y - f * vy) < b.r + s.robot_r + s.margin:
                blocking.add(b.number)
        if blocking:
            self.blockers |= blocking
            self.clear_since = None
            if self.detour is None:
                self.detour = [t, o.distance, set()]
                self.say(t, f"Detour {len(self.detours) + 1} started (obstacle {', '.join(map(str, sorted(blocking)))} in the way)")
            self.detour[2] |= blocking
        elif self.detour is not None:
            if self.clear_since is None:
                self.clear_since = (t, o.distance)
            elif t - self.clear_since[0] > 0.3:
                self.end_detour(*self.clear_since)

    def end_detour(self, t, distance):
        start, start_distance, blockers = self.detour
        self.detours.append((start, t, distance - start_distance, blockers))
        self.say(t, f"Detour {len(self.detours)} over: {t - start:.1f} s, {distance - start_distance:.2f} m")
        self.detour = None

    def finish(self, why, t):
        if self.reported:
            self.say(t, why)
        self.result, self.finished = why, True
        self.report(t)
        return 0.0, 0.0, WHITE

    def report(self, t):
        if self.reported:
            return
        self.reported = True
        if self.detour is not None:
            self.end_detour(t, self.odo.distance)
        s, o = self.s, self.odo
        straight = math.hypot(o.x, o.y)
        lines = ["", "=" * 60, "TASK A REPORT", "=" * 60,
                 f"Result            : {self.result}",
                 f"Total time        : {t:.1f} s (straight run: {straight / (s.cruise * s.max_speed):.1f} s)",
                 f"Distance driven   : {o.distance:.2f} m (straight line: {straight:.2f} m)",
                 f"Obstacles counted : {self.map.count}",
                 f"Obstacles avoided : {len(self.blockers)} (they blocked the straight line to B)",
                 f"Detours           : {len(self.detours)}, total {sum(e - b for b, e, _, _ in self.detours):.1f} s"]
        for i, (b, e, d, obs) in enumerate(self.detours, 1):
            lines.append(f"  detour {i}: {b:.1f}-{e:.1f} s ({e - b:.1f} s), {d:.2f} m, "
                         f"obstacles {', '.join(map(str, sorted(obs)))}")
        lines += [f"Final position    : x={o.x:.2f} m, y={o.y:+.2f} m", "=" * 60]
        print("\n".join(lines))

    def send(self, tbot, left, right, light):
        self.cmd = (left, right)
        tbot.set_motor_speeds(clamp(left * self.s.left_trim, -1, 1), clamp(right * self.s.right_trim, -1, 1))
        self.set_light(tbot, light)

    def set_light(self, tbot, light):
        if light != self.light:
            self.light = light
            tbot.fill_underlighting(light)


# =============================================================================
# Simulator entry point
# =============================================================================
SIM = Settings()
_run = {"tbot": None, "task": None}


def robot_control(tbot):
    """Called every frame by simulator_task_a.py. A new scene starts a new run."""
    if _run["tbot"] is not tbot:
        if _run["task"] is not None and _run["task"].t0 is not None:
            _run["task"].report(_run["task"].t_prev - _run["task"].t0)
        _run["tbot"], _run["task"] = tbot, TaskA(SIM)
        print("\n--- New Task A run ---")
    _run["task"].step(tbot, tbot.get_camera_image(), tbot.read_distance(), time.monotonic())


def process_camera_frame(image):
    """For webcam_camera.py: what the camera detects."""
    s = robot_settings()
    blobs, row = find_obstacles(image, s), find_line(image, s)
    debug = image.copy()
    if row is not None:
        y = int(row * image.shape[0])
        cv2.line(debug, (0, y), (image.shape[1], y), (255, 0, 255), 3)
    return debug, (f"Obstacles at {[round(math.degrees(b.bearing)) for b in blobs]} deg, "
                   f"line {'row %.2f' % row if row is not None else 'not seen'}")


# =============================================================================
# Real Trilobot
# =============================================================================
def read_echo(tbot):
    try:
        return tbot.read_distance(timeout=30, samples=3)
    except Exception as error:      # lgpio can fail if the echo pin is still claimed
        print("Distance read failed:", error)
        return None


def main():
    p = argparse.ArgumentParser(description="AGR9027 Task A on the Trilobot")
    p.add_argument("--goal", type=float, default=2.0, help="metres from A to the target line")
    p.add_argument("--corridor", type=float, default=1.0, help="metres the robot may go either side")
    p.add_argument("--line-colour", default="BLACK", choices=sorted(HSV_RANGES))
    p.add_argument("--line-row", type=float, default=0.90, help="image row of the line with the robot on it")
    p.add_argument("--obstacle-colour", default="RED", choices=sorted(HSV_RANGES))
    p.add_argument("--no-line", action="store_true", help="stop by odometry only")
    p.add_argument("--calibrate", choices=("drive", "turn", "sensors"))
    p.add_argument("--seconds", type=float, default=2.0)
    args = p.parse_args()

    from trilobot import Trilobot, BUTTON_A
    from picamera2 import Picamera2
    s = robot_settings(goal_m=args.goal, corridor_m=args.corridor, line_colour=args.line_colour,
                       line_row=args.line_row, obstacle_colour=args.obstacle_colour,
                       detect_line=not args.no_line)
    tbot = Trilobot()
    camera = Picamera2()
    camera.configure(camera.create_video_configuration(main={"size": (320, 240), "format": "RGB888"}))
    camera.start()
    time.sleep(1.0)
    try:
        if args.calibrate == "drive":
            print(f"Driving straight for {args.seconds} s: measure the distance in metres.")
            tbot.set_motor_speeds(s.cruise * s.left_trim, s.cruise * s.right_trim)
            time.sleep(args.seconds)
            tbot.stop()
            print(f"ROBOT_MAX_SPEED = distance / {args.seconds * s.cruise:.2f}. "
                  "If it curved right lower ROBOT_LEFT_TRIM; if left, ROBOT_RIGHT_TRIM.")
        elif args.calibrate == "turn":
            print(f"Spinning left for {args.seconds} s: measure the angle in degrees.")
            tbot.set_motor_speeds(-s.turn * s.left_trim, s.turn * s.right_trim)
            time.sleep(args.seconds)
            tbot.stop()
            print(f"ROBOT_WHEEL_BASE = {2 * s.max_speed * s.turn * args.seconds:.3f} / radians(angle)")
        elif args.calibrate == "sensors":
            print("Park the robot on the line: the row shown is your --line-row. Button A stops.")
            while not tbot.read_button(BUTTON_A):
                image = camera.capture_array()
                row = find_line(image, s)
                print(f"echo {read_echo(tbot)} cm | obstacles at "
                      f"{[round(math.degrees(b.bearing)) for b in find_obstacles(image, s)]} deg | "
                      f"line row {None if row is None else round(row, 2)}")
                time.sleep(0.2)
        else:
            task = TaskA(s)
            print(f"Task A: target line {s.goal_m} m ahead. Button A aborts.")
            while not task.finished and not tbot.read_button(BUTTON_A):
                task.step(tbot, camera.capture_array(), read_echo(tbot), time.monotonic())
            if not task.finished:
                task.result = "aborted with button A"
                task.report(time.monotonic() - task.t0)
    except KeyboardInterrupt:
        print("Stopped")
    finally:
        tbot.disable_motors()
        tbot.fill_underlighting(BLACK)
        camera.stop()


if __name__ == "__main__":
    main()
