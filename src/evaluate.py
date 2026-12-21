"""Score a trained pilot on fresh seeds, next to the classic autopilot and a random pilot.

  python src/evaluate.py runs/s1_cruise                 # on the task it was trained on
  python src/evaluate.py runs/s3_land --task mission     # same pilot, harder exam
  python src/evaluate.py runs/s3_land --wind 5 --gust 1  # same pilot, windier day
  python src/evaluate.py runs/s5_mission --failures      # + list the seed of every failed episode

With --failures, type a listed seed into the viewer (same run, task, wind, gust, mission start)
and you watch exactly that episode.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).parent))
from plane import TASKS, PlaneEnv  # noqa: E402
from plane import autopilot  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--episodes", type=int, default=100)
ap.add_argument("--task", choices=TASKS)
ap.add_argument("--wind", type=float)
ap.add_argument("--gust", type=float)
ap.add_argument("--random-start", action="store_true",
                help="mission only: start on a random leg like in training (default: full flight from the runway)")
ap.add_argument("--seed0", type=int, default=10_000, help="eval seeds start here (training never used them)")
ap.add_argument("--failures", action="store_true",
                help="list seed + outcome of every failed RL / autopilot episode, to replay in the viewer")
a = ap.parse_args()

cfg = yaml.safe_load(open(a.run / "config.yaml"))
env_cfg = dict(cfg["env"])
for key, val in (("task", a.task), ("wind_max", a.wind), ("gust_sigma", a.gust)):
    if val is not None:
        env_cfg[key] = val
model = PPO.load(a.run / "model", device="cpu")


def run(policy, seed):
    env = PlaneEnv(**env_cfg)
    full = env_cfg.get("task") == "mission" and not a.random_start
    obs, _ = env.reset(seed=seed, options={"start_leg": 0} if full else None)
    total, done, info = 0.0, False, {}
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs, env))
        total += r
        done = term or trunc
    sink = env.touchdown["sink"] if env.touchdown and info["outcome"] in ("landed", "hard landing") else np.nan
    return total, info["is_success"], info["crashed"], env.steps, sink, info["outcome"]


pilots = {
    "RL": lambda o, e: model.predict(o, deterministic=True)[0],
    "autopilot": lambda o, e: autopilot.act(e),
    "random": lambda o, e: e.action_space.sample(),
}
print(f"task={env_cfg['task']} wind={env_cfg.get('wind_max', 0)} gust={env_cfg.get('gust_sigma', 0)} "
      f"episodes={a.episodes}")
failed = {}
for name, pol in pilots.items():
    rows = [run(pol, a.seed0 + i) for i in range(a.episodes)]
    res = np.array([r[:5] for r in rows], dtype=float)
    outcomes = Counter(r[5] for r in rows).most_common(3)
    sink = np.nanmean(res[:, 4]) if np.isfinite(res[:, 4]).any() else float("nan")
    print(f"{name:10s} success {100 * res[:, 1].mean():5.1f}%  crash {100 * res[:, 2].mean():5.1f}%  "
          f"reward {res[:, 0].mean():7.1f}  touchdown sink {sink:4.2f} m/s   {dict(outcomes)}")
    if a.failures and name != "random":
        failed[name] = [(a.seed0 + i, r[5], r[4]) for i, r in enumerate(rows) if not r[1]]

if a.failures:
    start = ("random leg" if a.random_start else "runway") if env_cfg["task"] == "mission" else "-"
    print(f"\nFailed episodes. Replay in the viewer with: run={a.run.name} task={env_cfg['task']} "
          f"mission start={start} wind={env_cfg.get('wind_max', 0)} gust={env_cfg.get('gust_sigma', 0)}, "
          f"pilot as listed, seed as listed.")
    for name, fails in failed.items():
        print(f"{name}: {len(fails)} failed" + ("" if fails else " (none)"))
        for seed, outcome, sink in fails:
            extra = f"  sink {sink:.2f} m/s" if np.isfinite(sink) else ""
            print(f"  seed {seed}  {outcome}{extra}")
