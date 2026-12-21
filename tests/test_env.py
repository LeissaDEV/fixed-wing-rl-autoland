"""Sanity checks for the sim. Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plane import OBS_DIM, TASKS, PlaneEnv  # noqa: E402
from plane import autopilot  # noqa: E402
from plane import mission as ms  # noqa: E402


def fly(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    done, info = False, {}
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs, env))
        assert obs.shape == (OBS_DIM,) and np.all(np.isfinite(obs)) and np.isfinite(r)
        done = term or trunc
    return info


@pytest.mark.parametrize("task", TASKS)
def test_random_pilot_runs_and_observations_stay_sane(task):
    env = PlaneEnv(task=task, wind_max=5, gust_sigma=1)
    fly(env, lambda o, e: e.action_space.sample(), seed=0)


@pytest.mark.parametrize("task", TASKS)
def test_every_task_is_flyable_by_the_classic_autopilot(task):
    """If this fails, the physics or the task is broken, not your RL."""
    env = PlaneEnv(task=task)
    wins = sum(fly(env, lambda o, e: autopilot.act(e), seed=s)["is_success"] for s in range(5))
    assert wins >= 4


def test_level_flight_needs_power():
    """Throttle closed and nose level: the plane must lose altitude (no free energy)."""
    env = PlaneEnv(task="cruise")
    env.reset(seed=0)
    h0 = env.s.h
    for _ in range(100):
        env.step(np.array([-0.2, 0.0, -1.0]))
    assert env.s.h < h0 - 5


def test_full_nose_up_stalls():
    env = PlaneEnv(task="cruise")
    env.reset(seed=0)
    for _ in range(30):
        env.step(np.array([1.0, 0.0, 0.0]))
    assert env.s.alpha > env.p.alpha_stall


def test_circuit_closes_on_the_runway():
    segs = ms.circuit()
    for s1, s2 in zip(segs, segs[1:]):
        assert np.allclose(s1.b, s2.a)
    assert segs[0].phase == "takeoff" and segs[-1].phase == "land"
    assert ms.on_runway(segs[-1].b[0], segs[-1].b[1])


def _flare_pair(w_flare, sink):
    """Same plane, 2 m above the runway on final, sinking at `sink` m/s: reward with/without the flare term."""
    rewards = []
    for wf in (0.0, w_flare):
        env = PlaneEnv(task="land", w_flare=wf)
        env.reset(seed=0)
        s = env.s
        s.x, s.y, s.h, s.psi, s.phi, s.V = -110.0, 0.0, 2.0, 0.0, 0.0, 15.0
        s.gamma = -np.arcsin(sink / s.V)
        s.vel = np.array([s.V * np.cos(s.gamma), 0.0, -sink])
        obs, r, *_ = env.step(np.zeros(3))
        rewards.append((obs, r))
    return rewards


def test_flare_term_is_off_by_default_and_keeps_the_observation():
    env = PlaneEnv(task="land")
    assert env.cfg["w_flare"] == 0.0
    (o0, _), (o1, _) = _flare_pair(0.5, sink=2.0)
    assert np.allclose(o0, o1)          # same obs: --init from older runs still works


def test_flare_term_punishes_sinking_fast_near_the_ground():
    (_, r_off), (_, r_on) = _flare_pair(0.5, sink=2.5)
    assert r_on < r_off - 0.3
    (_, r_off), (_, r_on) = _flare_pair(0.5, sink=0.3)   # gentle flare: no flare penalty
    assert r_on >= r_off


def _float_reward(**cfg):
    """Plane 0.5 m above the runway, 100 m past the aim point, level: one step's reward."""
    env = PlaneEnv(task="land", w_flare=0.5, **cfg)
    env.reset(seed=0)
    s = env.s
    s.x, s.y, s.h, s.psi, s.phi, s.V, s.gamma = ms.TOUCHDOWN_X + 100, 0.0, 0.5, 0.0, 0.0, 15.0, 0.0
    s.vel = np.array([15.0, 0.0, 0.0])
    return env.step(np.zeros(3))[1]


def test_anti_float_is_off_by_default_and_punishes_floating_when_on():
    assert PlaneEnv(task="land").cfg["w_float"] == 0.0
    assert _float_reward(w_float=0.05) < _float_reward() - 0.05
