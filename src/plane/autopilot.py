"""A classic hand-tuned autopilot (P controllers + a few if-rules). No learning.

Why it is here: it is the BASELINE your RL policy has to beat. It also proves every task is
flyable in this sim, so if PPO fails, the problem is in training, not in the physics.
It reads the plane's state directly (cheating a bit: the policy only gets the observation).
"""
import numpy as np

from . import mission as ms


def act(env):
    s = env.s
    seg, along, cross, h_ref, remaining = env._guidance()
    # lateral: aim at a point 40 m ahead on the line, bank proportional to the course error
    course_wanted = seg.course - np.arctan2(cross, 40.0)
    bank = np.clip(2.0 * ms.wrap(course_wanted - env._course()), -1, 1)
    # vertical: climb/descend angle proportional to altitude error
    gamma_wanted = np.clip(0.05 * (h_ref - s.h), -0.2, 0.25)
    flare = seg.phase == "land" and s.h < 6
    if flare:
        gamma_wanted = -0.04
    alpha = np.clip(3.0 * (gamma_wanted - s.gamma), -1, 1)
    throttle = np.clip(0.4 * (seg.v_ref - s.V) + 2 * gamma_wanted, -1, 1)
    if flare:
        throttle = -1.0
    if s.on_ground:  # takeoff roll: full power, steer with the nose wheel, rotate at 10 m/s
        bank = np.clip(2 * ms.wrap(seg.course - s.psi) - 0.1 * cross, -1, 1)
        alpha = 1.0 if s.V > 10 else -0.3
        throttle = 1.0
    return np.array([alpha, bank, throttle], dtype=np.float32)
