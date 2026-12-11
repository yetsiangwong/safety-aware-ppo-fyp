"""Road geometry for the 3D showcase: an expressway and a city avenue.

HighwayEnv simulates a straight multi-lane road. Here its coordinates are read
as road-aligned (Frenet) coordinates: s = distance along the road, d = lateral
offset of lane centres (lane 0 at d = 0, 4 m apart). A route bends and lifts
that road in 3D. The policy therefore sees exactly the inputs it was trained
on; curves change the display plus the curve speed physics in `sim.py`, and
slopes change longitudinal physics and line of sight.

Lane index increases to the LEFT in the display (left-hand traffic, as in
Malaysia): HighwayEnv's "right" lane is the slow lane, here the leftmost lane.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

LANE_WIDTH = 4.
LANES = 4
STEP = 1.  # Centreline sample spacing [m].
BANK_PIVOT = -4.1  # Banked roads tilt about the median barrier.

# Natural ground of the expressway corridor: rolling hills, as sum of
# amp*sin(2*pi*x/lx + px)*cos(2*pi*y/ly + py). The browser draws the same terrain.
TERRAIN_WAVES = [(16., 2600., 1900., .3, 1.1), (8., 1100., 1400., 2., .4),
                 (4.5, 470., 560., 1.3, 2.2), (2., 230., 270., .7, 1.7)]


def natural_ground(x, y):
    return sum(a*np.sin(2*np.pi*x/lx + px)*np.cos(2*np.pi*y/ly + py) for a, lx, ly, px, py in TERRAIN_WAVES)


@dataclass
class Junction:
    s: float          # Centre of the junction box along the route.
    stop_s: float     # Stop line for our direction.
    exit_s: float     # End of the junction box.
    turn: int         # 0 straight, +1 left, -1 right.
    light: int        # Index of the signal controlling our approach.


@dataclass
class Route:
    kind: str
    loop: bool
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    curvature: np.ndarray       # Signed, + = turning left, at d = 0.
    z: np.ndarray
    junctions: list = field(default_factory=list)
    speed_limit: float | None = None
    bank: np.ndarray | None = None  # Superelevation (rise per metre towards -d), + in left turns.
    features: dict = field(default_factory=dict)  # Display-only furniture (bridges, interchange).

    def __post_init__(self):
        if self.bank is None:
            self.bank = np.zeros_like(self.s)
        self.finish()

    def finish(self):
        """Cache plain-float arrays: sampling runs thousands of times per step."""
        self._z = self.z.tolist()
        self._x, self._y = self.x.tolist(), self.y.tolist()
        self._heading = np.unwrap(self.heading).tolist()
        self._k = self.curvature.tolist()
        self._bank = self.bank.tolist()
        window = int(210/STEP)
        k = np.abs(self.curvature)
        padded = np.concatenate([k, k[:window] if self.loop else np.zeros(window)])
        self._window_k = [float(padded[i:i + window].max()) for i in range(len(k))]

    @property
    def length(self):
        return float(self.s[-1])

    def wrap(self, s):
        return s % self.length if self.loop else min(max(s, 0.), self.length - STEP)

    def _lerp(self, values, s):
        i = min(max(self.wrap(float(s))/STEP, 0.), len(values) - 1.0001)
        lo = int(i)
        t = i - lo
        return values[lo]*(1 - t) + values[lo + 1]*t

    def elevation(self, s):
        return self._lerp(self._z, s)

    def grade(self, s):
        return (self._lerp(self._z, s + 1.) - self._lerp(self._z, s - 1.))/2.

    def lane_curvature(self, s, d):
        k = self._lerp(self._k, s)
        return k/max(1 - k*d, .2)

    def max_curvature_ahead(self, s):
        """Largest |curvature| at d = 0 within the next 210 m."""
        return self._window_k[int(min(max(self.wrap(float(s))/STEP, 0), len(self._window_k) - 1))]

    def pose(self, s, d, relative_heading=0.):
        """World pose (x, y, z, yaw, pitch, roll) of a point at road coordinates (s, d).

        roll > 0 lowers the vehicle's left side (+d), as on a left-hand bend."""
        heading = self._lerp(self._heading, s)
        bank = self._lerp(self._bank, s)
        x = self._lerp(self._x, s) - math.sin(heading)*d
        y = self._lerp(self._y, s) + math.cos(heading)*d
        z = self._lerp(self._z, s) - bank*(d - BANK_PIVOT)
        return x, y, z, heading + relative_heading, math.atan(self.grade(s)), math.atan(bank)

    def geometry(self):
        """Compact description for the browser: one sample every 2 m."""
        idx = slice(None, None, 2)
        return {
            'kind': self.kind, 'loop': self.loop, 'length': self.length,
            'lanes': LANES, 'lane_width': LANE_WIDTH, 'step': 2*STEP,
            'x': np.round(self.x[idx], 2).tolist(), 'y': np.round(self.y[idx], 2).tolist(),
            'z': np.round(self.z[idx], 2).tolist(), 'heading': np.round(np.unwrap(self.heading)[idx], 4).tolist(),
            'curvature': np.round(self.curvature[idx], 5).tolist(), 'bank': np.round(self.bank[idx], 4).tolist(),
            'bank_pivot': BANK_PIVOT, 'terrain_waves': TERRAIN_WAVES if self.kind == 'highway' else [],
            'junctions': [vars(j) for j in self.junctions], 'speed_limit': self.speed_limit,
            'features': self.features,
        }


def _build(kind, segments, elevation, loop=False, junctions=(), speed_limit=None):
    """segments: ('S', length), ('A', radius, signed angle in degrees) or
    ('T', length, end curvature): a clothoid whose curvature changes linearly."""
    xs, ys, hs, ks = [0.], [0.], [0.], [0.]
    k = 0.
    for segment in segments:
        if segment[0] == 'S':
            steps, k0, k1 = int(round(segment[1]/STEP)), 0., 0.
        elif segment[0] == 'A':
            radius, angle = segment[1], math.radians(segment[2])
            steps = int(round(radius*abs(angle)/STEP))
            k0 = k1 = math.copysign(1/radius, angle)
        else:
            steps, k0, k1 = int(round(segment[1]/STEP)), k, segment[2]
        for i in range(steps):
            k = k0 + (k1 - k0)*(i + .5)/steps
            h = hs[-1] + k*STEP/2
            xs.append(xs[-1] + math.cos(h)*STEP)
            ys.append(ys[-1] + math.sin(h)*STEP)
            hs.append(hs[-1] + k*STEP)
            ks.append(k)
        k = k1
    s = np.arange(len(xs))*STEP
    if loop:  # Spread the small rounding gap evenly so the circuit closes exactly.
        ramp = s/s[-1]
        xs = np.asarray(xs) - (xs[-1] - xs[0])*ramp
        ys = np.asarray(ys) - (ys[-1] - ys[0])*ramp
        hs = np.asarray(hs) - (hs[-1] - hs[0] - 2*math.pi*round((hs[-1] - hs[0])/(2*math.pi)))*ramp
    k = np.convolve(np.asarray(ks), np.ones(9)/9, mode='same')  # Soften curvature steps for the speed physics.
    return Route(kind, loop, s, np.asarray(xs), np.asarray(ys), np.asarray(hs), k,
                 elevation(s), list(junctions), speed_limit)


def _curve(radius, angle, spiral=150.):
    """Expressway bend: clothoid in, circular arc, clothoid out (total turn = angle)."""
    k = math.copysign(1/radius, angle)
    arc = abs(angle) - math.degrees(spiral/radius)
    return [('T', spiral, k), ('A', radius, math.copysign(arc, angle)), ('T', spiral, 0.)]


def highway():
    """About 10 km of Malaysian expressway designed for 110 km/h (JKR/REAM-style
    alignment): bends of 900-2200 m radius with clothoid transitions and up to 6%
    superelevation; a vertical profile smoothed from the hills, grades at most 4.5%,
    with cuttings and embankments where the ground departs from it."""
    segments = [('S', 650), *_curve(1400, 12), ('S', 650), *_curve(950, -24), ('S', 500),
                *_curve(1800, 10), ('S', 800), *_curve(1100, 19), ('S', 550), *_curve(900, -25),
                ('S', 700), *_curve(2200, -9), ('S', 750), *_curve(1200, 17), ('S', 700), *_curve(1600, -14), ('S', 650)]
    route = _build('highway', segments, lambda s: np.zeros_like(s))
    ground = natural_ground(route.x, route.y)
    sigma = 260.  # Gaussian smoothing [m]: the designer's profile follows the land loosely.
    kernel = np.exp(-.5*(np.arange(-int(3*sigma), int(3*sigma) + 1)/sigma)**2)
    padded = np.pad(ground, len(kernel)//2, mode='edge')
    profile = np.convolve(padded, kernel/kernel.sum(), mode='valid')
    steepest = np.max(np.abs(np.gradient(profile, STEP)))
    if steepest > .045:
        profile = profile.mean() + (profile - profile.mean())*.045/steepest
    route.z = profile
    route.bank = np.sign(route.curvature)*np.minimum(.06, np.abs(route.curvature)*55)
    # Display furniture, placed on straights: overpasses and one diamond interchange.
    route.features = {'bridges': [1400., 5850., 8450.], 'interchange': 3650., 'exit_number': 214}
    route.finish()
    return route


def city():
    blocks = [(210, 0), (190, 0), (230, +1), (180, 0), (200, -1), (220, 0), (170, +1),
              (210, 0), (190, -1), (200, 0), (230, +1), (180, 0), (210, 0), (200, -1)]
    segments, junctions, s, radius = [], [], 0., 32.
    for light, (block, turn) in enumerate(blocks):
        segments.append(('S', block))
        s += block
        if turn:
            arc = radius*math.pi/2
            segments.append(('A', radius, 90*turn))
            junctions.append(Junction(s + arc/2, s - 6, s + arc + 4, turn, light))
            s += arc
        else:
            segments.append(('S', 24))
            junctions.append(Junction(s + 12, s - 6, s + 28, 0, light))
            s += 24
    return _build('city', segments, lambda s: np.zeros_like(s), junctions=junctions, speed_limit=15.)


ROUTES = {'highway': highway, 'city': city}
