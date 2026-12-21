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
