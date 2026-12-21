"""Gymnasium environment: a small plane learns to fly a fixed circuit.

Tasks (pick with PlaneEnv(task=...)), in the order you should train them:
  cruise   : hold a straight line, altitude and speed, in wind           (stage 1: stable flight)
  circuit  : fly the pattern legs upwind -> crosswind -> downwind -> base (stage 2: waypoint following)
  land     : start on final, follow the glide slope, touch down softly    (stage 3: landing)
  takeoff  : start stopped on the runway, take off, climb out             (stage 4: takeoff)
  mission  : all of it in one go: takeoff -> circuit -> landing           (final exam)

Every task uses the SAME observation and action, so a policy trained on one task can be
fine-tuned on the next (train.py --init). That is curriculum learning.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import aircraft as ac
from . import mission as ms

TASKS = ("cruise", "circuit", "land", "takeoff", "mission")
OBS_DIM = 21
MAX_STEPS = {"cruise": 600, "circuit": 1800, "land": 700, "takeoff": 700, "mission": 3200}

DEFAULTS = dict(
    task="cruise",
    dt=0.1,               # control step: 10 decisions per second
    substeps=2,           # physics runs at 20 Hz
    wind_max=0.0,         # m/s, steady wind (random direction each episode). Raise it once calm air works.
    gust_sigma=0.0,       # m/s, gust strength
    accept_radius=30.0,   # m, switch to the next leg this close to the end of the current one
    # --- landing judges ---
    land_max_sink=1.5,    # m/s: a "good" touchdown is softer than this
    crash_sink=3.0,       # m/s: harder than this breaks the plane
    land_max_bank_deg=10.0,
    land_max_misalign_deg=20.0,
    # --- reward weights (reward = progress - penalties + bonuses) ---
    w_progress=0.02,      # per metre flown along the route
    w_cross=0.05,
    w_alt=0.05,
    w_speed=0.02,
    w_bank=0.01,
    w_smooth=0.01,
    w_stall=0.2,
    bonus_waypoint=2.0,
    bonus_success=50.0,
    penalty_crash=50.0,
    penalty_lost=30.0,
    penalty_hard_landing=10.0,
    # --- optional flare shaping (OFF by default: w_flare=0 keeps the old reward exactly) ---
    # Below flare_height on final, the allowed sink rate shrinks with height:
    #   allowed = flare_min_sink + flare_k * h      (e.g. 1.5 m/s at 4 m, 1.0 at 2 m, 0.5 at 0 m)
    # and every m/s above it costs w_flare per step. The glide-slope altitude penalty (w_alt) is
    # switched off down there, because a real flare MEANS leaving the glide slope upwards.
    w_flare=0.0,
    flare_height=5.0,     # m above the runway where the flare starts
    flare_k=0.25,         # (m/s) of allowed sink per metre of height
    flare_min_sink=0.5,   # m/s allowed just before the wheels touch
    # --- optional anti-float (OFF by default). The flare reward alone can teach the plane to
    # float just above the runway and never touch down (all flare, no landing -> overshoot).
    # w_float: per-step cost of being airborne below flare_height PAST the aim point,
    #          growing with how far past it you are (x 1 per 100 m).
    # bonus_early_touchdown: extra bonus for a good landing near the aim point, fading to 0
    #          at the middle of the runway (x = 0).
    w_float=0.0,
    bonus_early_touchdown=0.0,
)


class PlaneEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, **cfg):
        unknown = set(cfg) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown env options: {unknown}")
        self.cfg = {**DEFAULTS, **cfg}
        if self.cfg["task"] not in TASKS:
            raise ValueError(f"task must be one of {TASKS}")
        self.p = ac.AircraftParams()
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(OBS_DIM,), dtype=np.float32)
        # [alpha command, bank command, throttle command], all in [-1, 1]
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        c = self.cfg
        task = c["task"]
        full = ms.circuit()
        if task == "cruise":
            self.segs, start = ms.straight_line(rng), 0
        elif task == "circuit":
            self.segs, start = full[1:5], int(rng.integers(0, 4))
        elif task == "land":
            self.segs, start = full[5:6], 0
        elif task == "takeoff":
            self.segs, start = full[0:2], 0
        else:
            self.segs = full
            start = 0 if rng.random() < 0.3 else int(rng.integers(1, 6))
        if options and "start_leg" in options:
            start = int(options["start_leg"])
        self.i = start
        self.s = self._spawn(self.segs[start], rng)
        self.wind = ac.Wind(rng, c["wind_max"], c["gust_sigma"])
        self.steps = 0
        self.prev_action = np.zeros(3)
        self.prev_along = ms.track(self.segs[self.i], self.s.x, self.s.y, self.s.h)[0]
        self.last_event = ""
        self.touchdown = None
        return self._obs(), {}

    def _spawn(self, seg, rng):
        s = ac.State()
        if seg.phase == "takeoff":
            s.x, s.y = seg.a[0], rng.uniform(-2, 2)
            s.psi = seg.course + np.radians(rng.uniform(-3, 3))
            s.on_ground, s.V = True, 0.0
            return s
        tight = seg.phase == "land"
        frac = rng.uniform(0.0, 0.5 if tight else 0.6)
        pos = seg.a + frac * (seg.b - seg.a)
        u = (seg.b[:2] - seg.a[:2]) / max(seg.length, 1e-6)
        left = np.array([-u[1], u[0]])
        off = rng.uniform(-25, 25) if tight else rng.uniform(-40, 40)
        s.x, s.y = pos[:2] + left * off
        s.h = max(15.0, pos[2] + (rng.uniform(-8, 8) if tight else rng.uniform(-20, 20)))
        s.psi = ms.wrap(seg.course + np.radians(rng.uniform(-20, 20) if tight else rng.uniform(-45, 45)))
        s.V = rng.uniform(14, 20)
        s.alpha = np.radians(2)
        s.throttle = 0.3
        return s

    # ------------------------------------------------------------------ observation
    def _course(self):
        s = self.s
        gs = np.hypot(s.vel[0], s.vel[1])
        return float(np.arctan2(s.vel[1], s.vel[0])) if gs > 2.0 else s.psi

    def _guidance(self):
        seg = self.segs[self.i]
        along, cross, h_ref, remaining = ms.track(seg, self.s.x, self.s.y, self.s.h)
        return seg, along, cross, h_ref, remaining

    def _obs(self):
        s, p = self.s, self.p
        seg, along, cross, h_ref, remaining = self._guidance()
        track_err = ms.wrap(seg.course - self._course())
        nxt = self.segs[self.i + 1] if self.i + 1 < len(self.segs) else None
        turn = ms.wrap(nxt.course - seg.course) if nxt else 0.0
        phase = np.array([seg.phase == ph for ph in ms.PHASES], dtype=float)
        o = np.array([
            float(s.on_ground),
            np.clip(s.h / 100, 0, 3),
            np.clip(s.vel[2] / 5, -3, 3),
            np.clip((s.V - seg.v_ref) / 5, -3, 3),
            np.clip((s.h - h_ref) / 20, -3, 3),
            np.sin(track_err), np.cos(track_err),
            np.clip(cross / 30, -3, 3),
            s.phi / p.bank_max,
            s.alpha / np.radians(16),
            s.throttle * 2 - 1,
            np.clip(s.gamma / 0.5, -3, 3),
            np.clip(remaining / 300, -1, 3),
            np.sin(turn),
            *phase,
            *self.prev_action,
            np.sin(ms.wrap(s.psi - seg.course)),   # where the nose points vs the line (crab angle in crosswind)
        ], dtype=np.float32)
        return o

    # ------------------------------------------------------------------ step
    def step(self, action):
        c, p = self.cfg, self.p
        action = np.clip(np.asarray(action, dtype=float), -1, 1)
        events = {}
        for _ in range(c["substeps"]):
            ev = ac.step(self.s, p, action, self.wind, c["dt"] / c["substeps"])
            events.update(ev)
            if "touchdown" in ev:
                break
        self.steps += 1
        s = self.s
        seg, along, cross, h_ref, remaining = self._guidance()

        r, terminated, success, crashed, outcome = 0.0, False, False, False, ""
        # 1) progress along the route (the only "go forward" signal)
        r += c["w_progress"] * np.clip(along - self.prev_along, -5, 5)
        self.prev_along = along
        # 2) tracking penalties: stay on the line, at the line's altitude, at the leg's speed
        on_rwy_roll = s.on_ground and seg.phase == "takeoff"
        r -= c["w_cross"] * min(abs(cross) / (5 if on_rwy_roll else 20), 3)
        in_flare = (c["w_flare"] > 0 and seg.phase == "land" and not s.on_ground
                    and s.h < c["flare_height"])
        if not s.on_ground:
            if not in_flare:
                r -= c["w_alt"] * min(abs(s.h - h_ref) / 10, 3)
            r -= c["w_speed"] * min(abs(s.V - seg.v_ref) / 5, 3)
            r -= c["w_bank"] * (s.phi / p.bank_max) ** 2
        # 3) smooth controls (real servos and passengers hate bang-bang)
        r -= c["w_smooth"] * float(np.sum((action - self.prev_action) ** 2))
        # 4) stall
        if ac.stalled(s, p):
            r -= c["w_stall"]
        # 5) near the ground on final: sinking fast is bad (teaches the flare)
        if seg.phase == "land" and not s.on_ground and s.h < 5:
            r -= 0.1 * max(0.0, -s.vel[2] - c["land_max_sink"])
        # 6) optional flare shaping (see w_flare above)
        if in_flare:
            allowed = c["flare_min_sink"] + c["flare_k"] * max(s.h, 0.0)
            r -= c["w_flare"] * min(max(0.0, -s.vel[2] - allowed), 3.0)
        # 7) optional anti-float (see w_float above)
        if (c["w_float"] > 0 and seg.phase == "land" and not s.on_ground
                and s.h < c["flare_height"] and s.x > ms.TOUCHDOWN_X):
            r -= c["w_float"] * (1.0 + (s.x - ms.TOUCHDOWN_X) / 100.0)

        # --- touchdown judging
        if "touchdown" in events:
            td = events["touchdown"]
            self.touchdown = td
            misalign = abs(np.degrees(ms.wrap(td["psi"] - seg.course)))
            soft = td["sink"] <= c["land_max_sink"] and td["bank_deg"] <= c["land_max_bank_deg"]
            if not ms.on_runway(td["x"], td["y"]) or td["sink"] > c["crash_sink"] or td["bank_deg"] > 25:
                crashed, outcome = True, "crash: touched down off the runway or too hard"
            elif seg.phase == "land":
                if soft and misalign <= c["land_max_misalign_deg"]:
                    success, outcome = True, "landed"
                    q = 1 - td["sink"] / c["land_max_sink"]
                    r += c["bonus_success"] * (1 + 0.5 * q + 0.5 * (1 - abs(td["y"]) / ms.RUNWAY_HALF_WIDTH))
                    early = np.clip(1 - (td["x"] - ms.TOUCHDOWN_X) / (0.0 - ms.TOUCHDOWN_X), 0, 1)
                    r += c["bonus_early_touchdown"] * early
                else:
                    outcome = "hard landing"
                    r -= c["penalty_hard_landing"]
                terminated = True
            elif seg.phase == "takeoff" and td["sink"] < c["land_max_sink"]:
                r -= 1.0  # bounced back onto the runway during takeoff: allowed, but not great
            else:
                crashed, outcome = True, "crash: hit the ground"
        # --- on the ground: stay on the runway
        if s.on_ground and not terminated and not crashed:
            if not ms.on_runway(s.x, s.y):
                crashed, outcome = True, "crash: ran off the runway"
            elif seg.phase != "takeoff":
                crashed, outcome = True, "crash: on the ground outside the takeoff leg"
        # --- landing: flew past the end of the runway without touching down
        if not terminated and not crashed and seg.phase == "land" and not s.on_ground and s.x > ms.RUNWAY_X[1]:
            terminated, outcome = True, "overshot: never touched down"
            r -= c["penalty_lost"]
        # --- lost: too far off the route
        if not terminated and not crashed and (abs(cross) > 200 or abs(s.h - h_ref) > 100 or s.h > 400):
            terminated, outcome = True, "lost: left the route"
            r -= c["penalty_lost"]
        if crashed:
            terminated = True
            r -= c["penalty_crash"]

        # --- leg switching
        if not terminated:
            done_leg = (remaining < c["accept_radius"] and seg.phase != "land") or remaining < 0
            if seg.phase == "takeoff" and s.on_ground:
                done_leg = False
            if done_leg and seg.phase != "land":
                r += c["bonus_waypoint"]
                if self.i + 1 < len(self.segs):
                    self.i += 1
                    self.prev_along = ms.track(self.segs[self.i], s.x, s.y, s.h)[0]
                    self.last_event = f"leg -> {self.segs[self.i].name}"
                else:
                    success, terminated, outcome = True, True, "route complete"
                    r += c["bonus_success"]

        truncated = not terminated and self.steps >= MAX_STEPS[c["task"]]
        if truncated:
            outcome = "timeout"
            if c["task"] == "cruise":       # surviving the whole cruise in good shape IS the goal
                success = abs(cross) < 20 and abs(s.h - h_ref) < 10
                outcome = "held the line for 60 s" if success else "timeout: drifted off the line"
        self.prev_action = action
        info = {"is_success": float(success), "crashed": float(crashed), "outcome": outcome, "leg": self.i}
        return self._obs(), float(r), terminated, truncated, info
