"""Watch the plane in your browser.  Usage: python src/viewer.py [--port 8001] [--no-open]

Open http://localhost:8001 . Pick a run, a snapshot and a pilot, press play.
Leave it open while train.py runs in another terminal: curves update live, new snapshots appear.
Works before you train anything too: choose pilot = "classic autopilot" or "random".
No extra dependencies: Python's built-in http.server + one HTML file.
"""
import argparse
import json
import math
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from plane import TASKS, PlaneEnv  # noqa: E402
from plane import autopilot  # noqa: E402
from plane import mission as ms  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
PAGE = Path(__file__).parent / "viewer" / "index.html"
_models = {}


def safe_run(run):
    if not re.fullmatch(r"[\w.-]+", run) or run.startswith("."):
        raise ValueError(f"bad run name {run!r}")
    return run


def list_runs():
    out = []
    for run in sorted(p for p in RUNS.glob("*") if p.is_dir()):
        ckpts = []
        for f in (run / "checkpoints").glob("ppo_*_steps.zip"):
            m = re.match(r"ppo_(\d+)_steps", f.stem)
            if m:
                ckpts.append({"id": f"checkpoints/{f.stem}", "steps": int(m.group(1))})
        ckpts.sort(key=lambda c: c["steps"])
        if (run / "model.zip").exists():
            ckpts.append({"id": "model", "steps": None})
        cfg = yaml.safe_load(open(run / "config.yaml")) if (run / "config.yaml").exists() else {}
        out.append({"name": run.name, "checkpoints": ckpts, "env": cfg.get("env", {})})
    return out


def load_model(run, ckpt):
    from stable_baselines3 import PPO
    path = (RUNS / safe_run(run) / ckpt).resolve()
    if RUNS.resolve() not in path.parents:
        raise ValueError("bad path")
    key = (str(path), path.with_suffix(".zip").stat().st_mtime)
    if key not in _models:
        _models[key] = PPO.load(path, device="cpu")
    return _models[key]


def episode(q):
    env_cfg = {}
    run = q.get("run")
    if run:
        cfg_path = RUNS / safe_run(run) / "config.yaml"
        if cfg_path.exists():
            env_cfg = dict(yaml.safe_load(open(cfg_path))["env"])
    if q.get("task") in TASKS:
        env_cfg["task"] = q["task"]
    for key, name in (("wind_max", "wind"), ("gust_sigma", "gust")):
        if q.get(name) not in (None, ""):
            env_cfg[key] = float(q[name])
    pilot = q.get("pilot", "rl")
    model = load_model(run, q.get("ckpt", "model")) if pilot == "rl" else None
    env = PlaneEnv(**env_cfg)
    # mission: by default start stopped on the runway, so you see the WHOLE flight.
    # (In training, 70% of mission episodes start on a random leg instead: that is on purpose.)
    opts = {"start_leg": 0} if env.cfg["task"] == "mission" and q.get("start", "runway") == "runway" else None
    obs, _ = env.reset(seed=int(q.get("seed", 0)), options=opts)
    frames, total, done, info = [], 0.0, False, {"outcome": ""}

    def snap(action, reward):
        s = env.s
        seg, along, cross, h_ref, remaining = env._guidance()
        w = env.wind.vec
        frames.append({
            "x": round(s.x, 2), "y": round(s.y, 2), "h": round(s.h, 2), "psi": round(s.psi, 4),
            "phi": round(s.phi, 4), "alpha": round(s.alpha, 4), "gamma": round(s.gamma, 4),
            "V": round(s.V, 2), "vz": round(float(s.vel[2]), 2), "thr": round(s.throttle, 3),
            "ground": s.on_ground, "leg": env.i, "href": round(h_ref, 2), "cross": round(cross, 2),
            "wind": [round(float(w[0]), 2), round(float(w[1]), 2)],
            "action": [round(float(x), 3) for x in action],
            "reward": round(reward, 4), "total": round(total, 3),
        })

    snap([0.0, 0.0, 0.0], 0.0)
    while not done:
        if pilot == "rl":
            a = model.predict(obs, deterministic=True)[0]
        elif pilot == "autopilot":
            a = autopilot.act(env)
        else:
            a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        total += r
        done = term or trunc
        snap(a, float(r))
    segs = [{"a": s.a.round(1).tolist(), "b": s.b.round(1).tolist(), "phase": s.phase, "name": s.name,
             "v_ref": s.v_ref} for s in env.segs]
    td = env.touchdown
    return {
        "dt": env.cfg["dt"], "task": env.cfg["task"], "segs": segs, "frames": frames,
        "runway": {"x": list(ms.RUNWAY_X), "half_width": ms.RUNWAY_HALF_WIDTH, "touchdown_x": ms.TOUCHDOWN_X},
        "outcome": info.get("outcome", ""), "success": bool(info.get("is_success", 0)),
        "touchdown": None if td is None else {k: (round(v, 3) if isinstance(v, float) else v) for k, v in td.items()},
        "wind_max": env.cfg["wind_max"], "gust": env.cfg["gust_sigma"],
    }


def curves(run, window=100):
    import pandas as pd
    files = sorted((RUNS / safe_run(run) / "monitor").glob("*.monitor.csv"))
    dfs = []
    for f in files:
        try:
            dfs.append(pd.read_csv(f, skiprows=1))
        except Exception:  # file still being written
            pass
    dfs = [d for d in dfs if len(d)]
    if not dfs:
        return {"steps": [], "reward": [], "success": [], "crash": [], "length": [], "episodes": 0}
    df = pd.concat(dfs).sort_values("t").reset_index(drop=True)
    steps = df["l"].cumsum()
    sm = lambda s: s.rolling(window, min_periods=1).mean()  # noqa: E731
    idx = np.unique(np.linspace(0, len(df) - 1, min(len(df), 400)).astype(int))
    clean = lambda s: [None if (isinstance(v, float) and math.isnan(v)) else v for v in s]  # noqa: E731
    return {"steps": steps.iloc[idx].tolist(), "reward": clean(sm(df["r"]).iloc[idx].round(2).tolist()),
            "success": clean((sm(df["is_success"].astype(float)) * 100).iloc[idx].round(1).tolist()),
            "crash": clean((sm(df["crashed"].astype(float)) * 100).iloc[idx].round(1).tolist()),
            "length": clean(sm(df["l"]).iloc[idx].round(1).tolist()), "episodes": len(df)}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/runs":
                return self.send(200, list_runs())
            if u.path == "/api/episode":
                return self.send(200, episode(q))
            if u.path == "/api/curves":
                return self.send(200, curves(q["run"]))
            self.send(404, {"error": "not found"})
        except Exception as e:
            self.send(500, {"error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)  # 8000 is the rover viewer
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    RUNS.mkdir(exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://localhost:{a.port}"
    print(f"Plane viewer on {url}  (Ctrl+C to stop)")
    if not a.no_open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
