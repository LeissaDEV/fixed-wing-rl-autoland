"""The runway and the pre-planned circuit (traffic pattern), plus the guidance math.

Every task is "follow a list of 3D line segments". A segment has a phase:
  takeoff : roll down the runway, lift off, climb
  path    : fly the line at a fixed altitude/speed (the circuit legs)
  land    : follow the glide slope down to the touchdown point

Guidance turns the plane's position into a few numbers the policy can use:
cross-track error (how far left/right of the line), altitude error against the line,
track error (difference between where the line goes and where the plane is going).
The waypoints are fixed. Nothing here moves, reacts, or depends on anything the plane sees.
"""
from dataclasses import dataclass

import numpy as np

RUNWAY_X = (-150.0, 150.0)   # runway along the x axis, heading 0
RUNWAY_HALF_WIDTH = 10.0
TAKEOFF_X = -140.0
TOUCHDOWN_X = -100.0         # aim point on the runway
PHASES = ("takeoff", "path", "land")


@dataclass
class Segment:
    a: np.ndarray      # start (x, y, h)
    b: np.ndarray      # end   (x, y, h)
    phase: str
    v_ref: float       # target airspeed on this leg (m/s)
    name: str

    @property
    def length(self):
        return float(np.linalg.norm(self.b[:2] - self.a[:2]))

    @property
    def course(self):
        d = self.b[:2] - self.a[:2]
        return float(np.arctan2(d[1], d[0]))


def circuit(pattern_alt=60.0, leg_out=450.0, width=300.0, glide_deg=6.0):
    """Left-hand traffic pattern around the runway. Returns the full mission as segments.

          downwind  <-----------------------------
         |                                        ^
    base |                                        | crosswind
         v                                        |
          final --> [=== runway ===] --> upwind --
    """
    final_len = pattern_alt / np.tan(np.radians(glide_deg))
    fx = TOUCHDOWN_X - final_len                       # where final starts
    P = lambda x, y, h: np.array([x, y, h], dtype=float)  # noqa: E731
    wp = [
        P(TAKEOFF_X, 0, 0),
        P(RUNWAY_X[1], 0, 15),
        P(leg_out, 0, pattern_alt),
        P(leg_out, width, pattern_alt),
        P(fx, width, pattern_alt),
        P(fx, 0, pattern_alt),
        P(TOUCHDOWN_X, 0, 0),
    ]
    spec = [("takeoff", 16.0, "takeoff roll"), ("path", 17.0, "upwind climb"), ("path", 17.0, "crosswind"),
            ("path", 17.0, "downwind"), ("path", 16.0, "base"), ("land", 15.0, "final")]
    return [Segment(wp[i], wp[i + 1], ph, v, n) for i, (ph, v, n) in enumerate(spec)]


def straight_line(rng, length=3000.0):
    """Stage 1: one long straight line at a random altitude and direction."""
    course = rng.uniform(-np.pi, np.pi)
    h = rng.uniform(50, 120)
    a = np.array([0.0, 0.0, h])
    b = a + np.array([np.cos(course) * length, np.sin(course) * length, 0.0])
    return [Segment(a, b, "path", 17.0, "cruise")]


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def track(seg: Segment, x, y, h):
    """Where is the plane relative to this segment?

    Returns along (m travelled along the line), cross (m, + = left of the line),
    h_ref (the altitude the line wants here), remaining (m to the end).
    """
    d = seg.b[:2] - seg.a[:2]
    L = max(np.linalg.norm(d), 1e-6)
    u = d / L
    rel = np.array([x, y]) - seg.a[:2]
    along = float(rel @ u)
    cross = float(u[0] * rel[1] - u[1] * rel[0])
    frac = np.clip(along / L, 0.0, 1.0)
    h_ref = float(seg.a[2] + frac * (seg.b[2] - seg.a[2]))
    return along, cross, h_ref, L - along


def on_runway(x, y, margin=0.0):
    return RUNWAY_X[0] - margin <= x <= RUNWAY_X[1] + margin and abs(y) <= RUNWAY_HALF_WIDTH + margin
