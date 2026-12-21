"""Train PPO on the plane.

  python src/train.py --name s1_cruise --task cruise
  python src/train.py --name s2_circuit --task circuit --init runs/s1_cruise     # continue from stage 1
  python src/train.py --name s1_wind --task cruise --wind 4 --gust 0.8 --init runs/s1_cruise

--init loads the weights of an earlier run and keeps learning on the new task (curriculum).
Every task has the same observation and action, which is what makes that possible.
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

sys.path.insert(0, str(Path(__file__).parent))
from plane import TASKS, PlaneEnv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--config", default="configs/ppo.yaml")
ap.add_argument("--task", choices=TASKS, help="override env.task")
ap.add_argument("--wind", type=float, help="override env.wind_max (m/s)")
ap.add_argument("--gust", type=float, help="override env.gust_sigma (m/s)")
ap.add_argument("--steps", type=int, help="override total_timesteps")
ap.add_argument("--seed", type=int, help="override seed")
ap.add_argument("--init", type=Path, help="start from this run's model.zip instead of random weights")
a = ap.parse_args()

cfg = yaml.safe_load(open(a.config))
env_cfg = dict(cfg.get("env", {}))
for key, val in (("task", a.task), ("wind_max", a.wind), ("gust_sigma", a.gust)):
    if val is not None:
        env_cfg[key] = val
steps = a.steps or cfg["total_timesteps"]
seed = cfg["seed"] if a.seed is None else a.seed
out = Path("runs") / a.name
if out.exists() and any(out.iterdir()):
    sys.exit(f"{out} already exists: pick another --name (runs are your lab notebook, do not overwrite them)")
(out / "monitor").mkdir(parents=True, exist_ok=True)
yaml.safe_dump({**cfg, "env": env_cfg, "total_timesteps": steps, "seed": seed,
                "init": str(a.init) if a.init else None}, open(out / "config.yaml", "w"))

# Small MLP: CPU beats the Mac GPU (MPS) here, the batches are too tiny to pay for the transfer.
torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

env = make_vec_env(
    lambda: PlaneEnv(**env_cfg), n_envs=cfg["n_envs"], seed=seed,
    monitor_dir=str(out / "monitor"), monitor_kwargs={"info_keywords": ("is_success", "crashed")},
)
if a.init:
    model = PPO.load(a.init / "model", env=env, device="cpu", tensorboard_log=str(out / "tb"))
    print(f"continuing from {a.init} on task={env_cfg['task']}")
else:
    model = PPO(
        "MlpPolicy", env, device="cpu", seed=seed, verbose=1, tensorboard_log=str(out / "tb"),
        n_steps=cfg["n_steps"], batch_size=cfg["batch_size"], n_epochs=cfg["n_epochs"],
        learning_rate=cfg["learning_rate"], gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"],
        clip_range=cfg["clip_range"], ent_coef=cfg["ent_coef"],
        policy_kwargs={"net_arch": cfg["net_arch"]},
    )
t0 = time.time()
# a snapshot every ~50k steps, so the viewer can replay how the pilot improved
ckpt = CheckpointCallback(save_freq=max(1, 49152 // cfg["n_envs"]), save_path=str(out / "checkpoints"),
                          name_prefix="ppo")
model.learn(total_timesteps=steps, tb_log_name="ppo", progress_bar=False, callback=ckpt,
            reset_num_timesteps=not a.init)
model.save(out / "model")
print(f"\nDone in {(time.time() - t0) / 60:.1f} min -> {out / 'model.zip'}")
print(f"Next: python src/evaluate.py runs/{a.name}    and/or    python src/viewer.py")
