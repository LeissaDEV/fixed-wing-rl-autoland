"""A small fixed-wing UAV, simulated as a "point mass with attitude".

Not a full 6-DOF flight model (no moments of inertia, no control-surface aerodynamics).
What it does model, because it matters for learning to fly:
  * lift and drag from angle of attack (alpha) and airspeed, so slow + high alpha = STALL
  * bank angle turns the plane (and costs lift: bank too much and you sink)
  * thrust, gravity, energy trade between speed and altitude
  * wind (steady + gusts) that pushes the plane over the ground and changes airspeed
  * a ground phase: wheels on the runway, rolling friction, liftoff, touchdown

The policy commands a TARGET alpha, a TARGET bank and a TARGET throttle; each one follows
its command with a small lag (like servos + an inner rate loop). So the RL agent is the
"pilot" / outer loop, not the servo loop. This is the usual split in real autopilots too.

Units: SI. Frame: x east, y north, h up. Heading psi in radians, 0 = +x, counter-clockwise.
"""
from dataclasses import dataclass, field

import numpy as np

G = 9.81
RHO = 1.225


@dataclass
class AircraftParams:
    mass: float = 2.5           # kg   (a 2.5 kg foam trainer, ~1.6 m wingspan)
    wing_area: float = 0.35     # m^2
    cl0: float = 0.30
    cl_alpha: float = 5.0       # per rad
    alpha_stall: float = np.radians(14)
    cd0: float = 0.03
    k_induced: float = 0.05
    thrust_max: float = 15.0    # N
    mu_roll: float = 0.04       # wheel friction on the runway
    tau_alpha: float = 0.25     # s, how fast alpha follows its command
    tau_bank: float = 0.4
    tau_throttle: float = 0.3
    alpha_cmd_range: tuple = (np.radians(-8), np.radians(16))   # +16 deg is past stall on purpose
    bank_max: float = np.radians(45)
    alpha_ground_max: float = np.radians(10)  # tail hits the runway beyond this


@dataclass
class State:
    x: float = 0.0
    y: float = 0.0
    h: float = 0.0
    V: float = 0.0          # airspeed (m/s) in the air; ground speed along heading when on the ground
    gamma: float = 0.0      # flight path angle relative to the air mass (rad)
    psi: float = 0.0        # heading (rad)
    phi: float = 0.0        # bank (rad)
    alpha: float = 0.0      # angle of attack (rad)
    throttle: float = 0.0   # 0..1
    on_ground: bool = False
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))  # ground-frame velocity (x, y, h)


class Wind:
    """Steady wind + Ornstein-Uhlenbeck gusts (random but smooth)."""

    def __init__(self, rng, speed_max=0.0, gust_sigma=0.0, gust_tau=2.0):
        speed = rng.uniform(0, speed_max)
        direction = rng.uniform(-np.pi, np.pi)
        self.steady = np.array([speed * np.cos(direction), speed * np.sin(direction), 0.0])
        self.gust = np.zeros(3)
        self.sigma, self.tau, self.rng = gust_sigma, gust_tau, rng

    def step(self, dt):
        if self.sigma > 0:
            a = np.exp(-dt / self.tau)
            noise = self.rng.normal(size=3) * self.sigma * np.sqrt(1 - a * a)
            noise[2] *= 0.3  # vertical gusts are weaker
            self.gust = a * self.gust + noise

    @property
    def vec(self):
        return self.steady + self.gust


def coeffs(p: AircraftParams, alpha):
    """Lift/drag coefficients. Past alpha_stall the lift collapses (that is a stall)."""
    if alpha <= p.alpha_stall:
        cl = p.cl0 + p.cl_alpha * alpha
    else:
        cl_max = p.cl0 + p.cl_alpha * p.alpha_stall
        cl = max(0.5, cl_max - 4.0 * (alpha - p.alpha_stall))
    cd = p.cd0 + p.k_induced * cl * cl + (0.5 * (alpha - p.alpha_stall) if alpha > p.alpha_stall else 0.0)
    return cl, cd


def step(s: State, p: AircraftParams, action, wind: Wind, dt: float):
    """Advance the aircraft by dt. action = [alpha_cmd, bank_cmd, throttle_cmd], each in [-1, 1].

    Returns a dict of events: touchdown (with sink rate etc.), liftoff.
    """
    a = np.clip(np.asarray(action, dtype=float), -1, 1)
    lo, hi = p.alpha_cmd_range
    alpha_cmd = lo + (a[0] + 1) / 2 * (hi - lo)
    bank_cmd = a[1] * p.bank_max
    thr_cmd = (a[2] + 1) / 2
    events = {}

    w_before = wind.vec.copy()
    wind.step(dt)
    w = wind.vec

    # first-order "servo" lags
    s.alpha += (alpha_cmd - s.alpha) * min(1.0, dt / p.tau_alpha)
    s.throttle += (thr_cmd - s.throttle) * min(1.0, dt / p.tau_throttle)
    m = p.mass
    T = s.throttle * p.thrust_max

    if s.on_ground:
        s.alpha = min(s.alpha, p.alpha_ground_max)
        s.phi = 0.0
        head = np.array([np.cos(s.psi), np.sin(s.psi), 0.0])
        v_air = max(0.0, s.V - float(w @ head))          # headwind -> more airspeed
        q = 0.5 * RHO * v_air ** 2 * p.wing_area
        cl, cd = coeffs(p, s.alpha)
        L, D = q * cl, q * cd
        normal = max(0.0, m * G - L)
        dV = (T - D - p.mu_roll * normal) / m
        if s.throttle < 0.05:
            dV -= 2.0 * (s.V > 0)  # wheel brakes when the throttle is closed
        s.V = max(0.0, s.V + dV * dt)
        # nose-wheel steering with the "bank" channel, weaker as speed rises
        s.psi += a[1] * 0.35 * dt * min(1.0, s.V / 4.0)
        s.gamma = 0.0
        s.vel = head * s.V
        s.x += s.vel[0] * dt
        s.y += s.vel[1] * dt
        if L > m * G and v_air > 1.0:      # liftoff: switch to flight with airspeed
            s.on_ground = False
            s.V = v_air
            s.gamma = 0.01
            events["liftoff"] = True
        return events

    # in flight: a sudden change of wind is a sudden change of airspeed (that is what a gust is)
    dir_air = np.array([np.cos(s.gamma) * np.cos(s.psi), np.cos(s.gamma) * np.sin(s.psi), np.sin(s.gamma)])
    s.V -= float((w - w_before) @ dir_air)

    bank_err = bank_cmd - s.phi
    s.phi += bank_err * min(1.0, dt / p.tau_bank)
    V = max(s.V, 1.0)
    q = 0.5 * RHO * V * V * p.wing_area
    cl, cd = coeffs(p, s.alpha)
    L, D = q * cl, q * cd
    dV = (T * np.cos(s.alpha) - D) / m - G * np.sin(s.gamma)
    dgamma = (L * np.cos(s.phi) + T * np.sin(s.alpha)) / (m * V) - G * np.cos(s.gamma) / V
    dpsi = L * np.sin(s.phi) / (m * V * max(np.cos(s.gamma), 0.2))
    s.V = max(0.5, s.V + dV * dt)
    s.gamma = float(np.clip(s.gamma + dgamma * dt, -1.2, 1.2))
    s.psi = float((s.psi + dpsi * dt + np.pi) % (2 * np.pi) - np.pi)

    air = s.V * np.array([np.cos(s.gamma) * np.cos(s.psi), np.cos(s.gamma) * np.sin(s.psi), np.sin(s.gamma)])
    s.vel = air + w
    s.x += s.vel[0] * dt
    s.y += s.vel[1] * dt
    s.h += s.vel[2] * dt

    if s.h <= 0.0:
        head = np.array([np.cos(s.psi), np.sin(s.psi), 0.0])
        events["touchdown"] = {
            "sink": float(-s.vel[2]),                    # m/s downward at contact
            "bank_deg": float(np.degrees(abs(s.phi))),
            "x": s.x, "y": s.y, "psi": s.psi,
            "ground_speed": float(np.hypot(s.vel[0], s.vel[1])),
        }
        s.h = 0.0
        s.on_ground = True
        s.V = max(0.0, float(s.vel @ head))
        s.gamma = 0.0
        s.phi = 0.0
    return events


def stalled(s: State, p: AircraftParams) -> bool:
    return (not s.on_ground) and s.alpha > p.alpha_stall
