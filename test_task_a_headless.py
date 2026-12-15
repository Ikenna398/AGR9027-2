"""Headless test bench for Task A: many random scenes, no window, fast.

Uses the simulator's own robot physics and scene generator with your
student_control.py, in simulated time. Run from the trilobot_simulator folder:

  python test_task_a_headless.py                      # 30 scenes per level
  python test_task_a_headless.py --levels 4 --scenes 50
  python test_task_a_headless.py --levels 2 --show 2003   # watch one scene's log
"""

import argparse
import contextlib
import io
import math
import os
import random
import sys
import types

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "task_a_obstacle_avoidance"))
import simulator_task_a as sim   # noqa: E402
import student_control as sc     # noqa: E402

clock = {"t": 1000.0}
sc.time = types.SimpleNamespace(monotonic=lambda: clock["t"], sleep=lambda s: None)


def run(level, seed, show=False, max_time=150.0):
    random.seed(seed)
    sim.COMPLEXITY_LEVEL = level
    a, b, obstacles = sim.make_world()
    tbot = sim.SimTrilobot(a, obstacles)
    jitter = random.Random(seed + 1)
    t, dt, closest, result = 0.0, 0.18, math.inf, "timeout"
    with contextlib.nullcontext() if show else contextlib.redirect_stdout(io.StringIO()):
        while t < max_time:
            clock["t"] += dt
            t += dt
            sc.robot_control(tbot)
            tbot._update(dt)
            dt = jitter.choice([31, 32, 33, 33, 33, 34, 34, 35, 40]) / 1000   # like a real pygame loop
            for o in obstacles:
                closest = min(closest, math.hypot(tbot.x - o.x, tbot.y - o.y) - o.radius - sim.ROBOT_RADIUS_M)
            if tbot.collided:
                result = "COLLISION"
                break
            if math.hypot(tbot.x - b[0], tbot.y - b[1]) < sim.GOAL_RADIUS_M:
                result = "success"
                break
    task = sc._run["task"]
    error = math.hypot(task.odo.x - (tbot.x - a[0]), task.odo.y + (tbot.y - a[1]))
    return result, t, closest, error, task.map.count, len(obstacles)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--scenes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", type=int, help="print the full log of one seed")
    args = parser.parse_args()
    if args.show is not None:
        print(run(args.levels[0], args.show, show=True))
        return
    for level in args.levels:
        rows = [(args.seed + 1000 * level + i,) + run(level, args.seed + 1000 * level + i)
                for i in range(args.scenes)]
        wins = [r for r in rows if r[1] == "success"]
        print(f"Level {level}: {len(wins)}/{len(rows)} reached B | "
              f"collisions {sum(r[1] == 'COLLISION' for r in rows)} | "
              f"mean time {sum(r[2] for r in wins) / max(1, len(wins)):.1f} s | "
              f"closest approach {min(r[3] for r in rows) * 100:.1f} cm | "
              f"odometry error max {max(r[4] for r in rows) * 100:.1f} cm", flush=True)
        for seed, result, t, closest, _, mapped, real in rows:
            if result != "success":
                print(f"   seed {seed}: {result} at {t:.0f} s, closest {closest * 100:.1f} cm, "
                      f"counted {mapped} of {real} obstacles")


if __name__ == "__main__":
    main()
