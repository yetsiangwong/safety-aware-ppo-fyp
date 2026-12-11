"""Simulation behind the 3D showcase.

The V21 final model drives the HighwayEnv ego exactly as in evaluation. On top
of it, and only for this showcase:

* Physics: road slope adds -g*grade to the ego's acceleration (traffic drivers
  compensate with the pedal), and tyre grip (weather) caps every vehicle's
  acceleration and braking at mu*g. A curve
  taken faster than grip allows ends the episode (loss of grip).
* Perception: in rain/haze/night, and over hill crests, the model only sees
  vehicles within the visibility distance and line of sight. The safety
  monitor (TTC, headway, near misses) still uses the true state.
* Rule layer (always shown in the HUD when it overrides the model): traffic
  signals, stopped queues, junction lane-change ban and speed limit in the
  city, and a curve-speed guard everywhere.
* Traffic is recycled around the ego so long runs stay dense. Surrounding
  vehicles follow IDM/MOBIL, obey signals and slow for curves.
"""
from __future__ import annotations

import math
import threading
import time
import types
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from highway_env.vehicle.behavior import IDMVehicle

from ..config import load_config
from ..envs import make_environment
from ..masking import PhysicalLaneMask
from ..scenarios import CASES, ScenarioWrapper
from .routes import LANE_WIDTH, LANES, ROUTES

G = 9.81
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELS = PROJECT_ROOT/'artifacts/models_v21_stable_ppo_100k/safety'
LEFT, IDLE, RIGHT, FASTER, SLOWER = range(5)
# HighwayEnv's lane index grows to the left in the left-hand-traffic display.
ACTION_LABELS = {LEFT: 'Change lane right', IDLE: 'Keep lane', RIGHT: 'Change lane left',
                 FASTER: 'Faster', SLOWER: 'Slower'}


@dataclass(frozen=True)
class Scene:
    title: str
    duration_s: int
    traffic_speed: tuple[float, float]


@dataclass(frozen=True)
class Weather:
    title: str
    grip: float
    visibility_m: float
    traffic_factor: float
    time_gap_factor: float = 1.


SCENES = {
    'highway': Scene('Highway (curves and hills)', 300, (20., 27.)),
    'city': Scene('City (traffic lights and junction turns)', 180, (10., 13.5)),
}
WEATHER = {
    'clear': Weather('Clear', .8, 200., 1.),
    'monsoon': Weather('Monsoon downpour', .45, 80., .8, 1.3),
    'haze': Weather('Haze (jerebu)', .8, 60., .85, 1.2),
    'night_rain': Weather('Night downpour', .45, 55., .75, 1.4),
}
EVENTS = {name: case.title for name, case in CASES.items()}
LIGHT_CYCLE, GREEN, AMBER = 38., 20., 3.


def light_states(index, t):
    """(our approach, cross street) signal at time t: 'G', 'A' or 'R'."""
    phase = (t + index*7.3) % LIGHT_CYCLE
    ours = 'G' if phase < GREEN else 'A' if phase < GREEN + AMBER else 'R'
    cross = 'G' if GREEN + AMBER + 2 <= phase < LIGHT_CYCLE - 3 else \
        'A' if LIGHT_CYCLE - 3 <= phase < LIGHT_CYCLE - 1 else 'R'
    return ours, cross


class Showcase:
    """One deterministic run: scene x weather x optional highway event."""

    def __init__(self, scene='highway', weather='clear', event='normal', seed=22, scene_seed=7000, guard=False):
        if scene not in SCENES or weather not in WEATHER or event not in CASES:
            raise ValueError('Unknown scene, weather or event')
        if scene != 'highway':
            event = 'normal'
        from sb3_contrib import MaskablePPO
        self.scene, self.weather, self.event = SCENES[scene], WEATHER[weather], event
        self.scene_key, self.weather_key = scene, weather
        self.guard = guard or scene == 'city'  # The city rule layer always includes it.
        self._visible = []
        self.route = ROUTES[scene]()
        folder = MODELS/f'seed_{seed}'
        config = load_config(folder/'training_config.json')
        config.environment['duration'] = self.scene.duration_s
        self.env = PhysicalLaneMask(ScenarioWrapper(make_environment(config, 'safety'), event))
        self.model = MaskablePPO.load(folder/'model.zip', device='cpu')
        self.raw = self.env.unwrapped
        self.frequency = float(config.environment['policy_frequency'])
        self.observation_wrappers = self._observation_wrappers()
        self.rng = np.random.default_rng(scene_seed)
        self.env.reset(seed=scene_seed)
        self.t = 0.
        self.steps = 0
        self.done = False
        self.status, self.reason = 'running', ''
        self.near_misses = self.lane_changes = 0
        self.ids: dict = {}
        self._setup_traffic()
        self.frames = [self._frame(IDLE, IDLE, '')]

    # Setup ------------------------------------------------------------------

    def _observation_wrappers(self):
        chain, env = [], self.env
        while isinstance(env, gym.Wrapper):
            if isinstance(env, gym.ObservationWrapper):
                chain.append(env)
            env = env.env
        return chain[::-1]  # Innermost first, the order observations are built in.

    @property
    def ego(self):
        return self.raw.vehicle

    def _others(self):
        return [v for v in self.raw.road.vehicles if v is not self.ego]

    def _event_vehicles(self):
        return set(self.env.get_wrapper_attr('event_vehicles'))

    def _setup_traffic(self):
        low, high = self.scene.traffic_speed
        ego = self.ego
        if self.scene_key == 'city':
            ego.speed = 12.
            ego.speed_index = ego.speed_to_index(10.)
            ego.target_speed = ego.index_to_speed(ego.speed_index)
        # Highway in clear weather keeps HighwayEnv's own traffic, as in training.
        retune = self.scene_key != 'highway' or self.weather_key != 'clear'
        for vehicle in self._others():
            if isinstance(vehicle, IDMVehicle) and retune:
                vehicle.target_speed = float(self.rng.uniform(low, high))*self.weather.traffic_factor
                vehicle.speed = min(vehicle.speed, vehicle.target_speed)
                vehicle.TIME_WANTED = vehicle.TIME_WANTED*self.weather.time_gap_factor
                # Drivers adapt to grip: plan gentler braking than the tyres can deliver.
                grip = self.weather.grip*G
                vehicle.COMFORT_ACC_MIN = max(vehicle.COMFORT_ACC_MIN, -.6*grip)
                vehicle.COMFORT_ACC_MAX = min(vehicle.COMFORT_ACC_MAX, .4*grip)
                vehicle.ACC_MAX = min(vehicle.ACC_MAX, grip)
        if retune:
            # As in HighwayEnv's fast variant: traffic cars do not crash into each other here,
            # so the run tests the ego, not IDM pile-ups. Ego collisions always count.
            for vehicle in self._others():
                vehicle.check_collisions = False
            # Spawn spacing suits dry 21-24 m/s traffic; open it up for longer gaps or faster traffic.
            spread = self.weather.time_gap_factor
            for vehicle in sorted(self._others(), key=self._s, reverse=True):
                ahead = self._s(vehicle) - self._s(ego)
                if ahead > 0 and spread > 1:
                    lane = vehicle.lane
                    s_new = self._s(ego) + ahead*spread
                    vehicle.position = lane.position(s_new, lane.local_coordinates(vehicle.position)[1])
        for vehicle in self.raw.road.vehicles:
            self._patch(vehicle)

    def _relocate(self, vehicle, s):
        for _ in range(8):
            lane_id = int(self.rng.integers(LANES))
            clear = all(abs(o.position[0] - s) > 30 or o.lane_index[2] != lane_id
                        for o in self.raw.road.vehicles if o is not vehicle)
            if clear:
                lane_index = ('0', '1', lane_id)
                lane = self.raw.road.network.get_lane(lane_index)
                vehicle.position = lane.position(s, 0)
                vehicle.heading = lane.heading_at(s)
                vehicle.lane_index = vehicle.target_lane_index = lane_index
                vehicle.lane = lane
                vehicle.speed = getattr(vehicle, 'target_speed', vehicle.speed)
                return

    def _patch(self, vehicle):
        if getattr(vehicle, '_showcase', False):
            return
        vehicle._showcase = True
        sim, original_step = self, vehicle.step

        # Traffic drivers offset the slope with the pedal, as people do; the ego's
        # controller does not, so the model meets the real slope physics.
        compensate = vehicle is not self.ego

        def step(dt):
            if not vehicle.crashed and vehicle.action:
                a = float(np.ravel(vehicle.action['acceleration'])[0])
                if not compensate:
                    a -= G*sim.route.grade(sim._s(vehicle))
                limit = sim.weather.grip*G
                a = min(max(a, -limit), limit)
                # Brakes stop a car; they never drive it backwards (IDM keeps braking at standstill).
                vehicle.action['acceleration'] = max(a, -vehicle.speed/dt)
            original_step(dt)
        vehicle.step = step
        if isinstance(vehicle, IDMVehicle):
            def acceleration(this, ego_vehicle, front_vehicle=None, rear_vehicle=None):
                a = IDMVehicle.acceleration(this, ego_vehicle, front_vehicle, rear_vehicle)
                if ego_vehicle is this:
                    a = min(a, sim._curve_acceleration(this), sim._signal_acceleration(this))
                return a
            vehicle.acceleration = types.MethodType(acceleration, vehicle)

    # Physics and rules ----------------------------------------------------------

    def _s(self, vehicle):
        return float(vehicle.position[0])

    def _speed_cap(self, s, d):
        k = abs(self.route.lane_curvature(s, d))
        return math.inf if k < 1e-5 else .85*math.sqrt(self.weather.grip*G/k)

    def _curve_acceleration(self, vehicle):
        """Strongest deceleration needed to respect upcoming curve speed caps."""
        s, d, v = self._s(vehicle), float(vehicle.position[1]), vehicle.speed
        k = self.route.max_curvature_ahead(s)
        if k < 1e-5 or v <= .85*math.sqrt(self.weather.grip*G*max(1 - k*(LANES - 1)*LANE_WIDTH, .2)/k):
            return math.inf  # Even the tightest lane ahead allows the current speed.
        needed = math.inf
        for ahead in range(6, 205, 6):
            cap = self._speed_cap(s + ahead, d)
            if v > cap:
                needed = min(needed, (cap**2 - v**2)/(2*ahead))
        here = self._speed_cap(s, d)
        if v > here:  # Already in the curve: settle back to the cap, no emergency stop.
            needed = min(needed, 2*(here - v))
        return needed

    def _next_junction(self, front_s):
        for junction in self.route.junctions:
            if junction.stop_s >= front_s - .5:
                return junction
        return None

    def _must_stop(self, junction, front_s, speed):
        ours, _ = light_states(junction.light, self.t)
        distance = junction.stop_s - front_s
        if ours == 'G' or distance > 120:
            return False, distance
        return ours == 'R' or speed**2/(2*max(distance, .1)) <= 3.5, distance

    def _signal_acceleration(self, vehicle):
        if self.scene_key != 'city':
            return math.inf
        front_s = self._s(vehicle) + vehicle.LENGTH/2
        junction = self._next_junction(front_s)
        if junction is None:
            return math.inf
        stop, gap = self._must_stop(junction, front_s, vehicle.speed)
        if not stop:
            return math.inf
        if gap < .5:
            return -vehicle.speed*3
        v = max(vehicle.speed, 0.)  # Stopped cars can roll back slightly; keep the power real.
        ab = -vehicle.COMFORT_ACC_MAX*vehicle.COMFORT_ACC_MIN
        wanted = vehicle.DISTANCE_WANTED + v*vehicle.TIME_WANTED + v*v/(2*math.sqrt(ab))
        return vehicle.COMFORT_ACC_MAX*(1 - (v/max(vehicle.target_speed, .1))**vehicle.DELTA - (wanted/gap)**2)

    def _in_junction(self, s, margin=25.):
        return any(j.stop_s - margin <= s <= j.exit_s for j in self.route.junctions)

    def _rule(self, action):
        """Return (final action, reason). The model's action is kept unless a rule applies."""
        ego, v = self.ego, self.ego.speed
        s, d = self._s(ego), float(ego.position[1])
        front_s = s + ego.LENGTH/2
        brake, hold, no_faster = [], [], []
        if self._curve_acceleration(ego) < -2.:
            brake.append('Curve speed limit')
        elif v > self._speed_cap(s, d) - .5:
            hold.append('Curve speed limit')
        if self.scene_key == 'city':
            limit = self.route.speed_limit
            if v > limit + 1:
                brake.append('Speed limit 54 km/h')
            elif ego.target_speed >= limit:
                hold.append('Speed limit 54 km/h')
            if action in (LEFT, RIGHT) and self._in_junction(s):
                hold.append('No lane change in junction')
            junction = self._next_junction(front_s)
            if junction is not None:
                stop, distance = self._must_stop(junction, front_s, v)
                ours, _ = light_states(junction.light, self.t)
                if stop:
                    label = 'Red light' if ours == 'R' else 'Amber light'
                    if v**2/(2*max(distance - 1, .3)) >= 1.8 or distance < 3:
                        brake.append(f'{label}: stopping')
                    elif v > 5.5 and distance < 45:
                        brake.append(f'{label}: approaching')
                    else:
                        hold.append(label)
            front, _ = self.raw.road.neighbour_vehicles(ego, ego.lane_index)
            if front is not None and front.speed < 2.5:
                gap = self._s(front) - s - (front.LENGTH + ego.LENGTH)/2
                if gap < 50:
                    if v**2/(2*max(gap - 3, .3)) >= 1.8:
                        brake.append('Stopped traffic ahead')
                    elif v > 5.5 and gap < 30:
                        brake.append('Stopped traffic ahead')
                    else:
                        hold.append('Stopped traffic ahead')
        if self.guard:
            front = self._perceived_front()
            if front is not None:
                gap = self._s(front) - s - (front.LENGTH + ego.LENGTH)/2
                closing = v - front.speed
                ttc = gap/closing if closing > .1 else math.inf
                if ttc < 3. or (gap < max(4., .5*v) and closing > -1.):
                    brake.append('Safety guard: car ahead too close')
                elif ttc < 5. or gap < v:
                    hold.append('Safety guard')
                elif gap < 8.:
                    # In a queue at walking pace TTC says nothing; keep 8 m, but let the
                    # model still change lanes to get round the obstruction.
                    no_faster.append('Safety guard: keep 8 m')
        if brake:
            return SLOWER, brake[0]
        if hold and action in (FASTER, LEFT, RIGHT):
            return IDLE, hold[0]
        if no_faster and action == FASTER:
            return IDLE, no_faster[0]
        return action, ''

    def _perceived_front(self):
        """Nearest vehicle ahead in the ego lane that the ego can currently perceive."""
        ego = self.ego
        s, lane = self._s(ego), ego.lane_index[2]
        ahead = [v for v in self._visible if v.lane_index[2] == lane and self._s(v) > s]
        return min(ahead, key=self._s, default=None)

    # Perception -----------------------------------------------------------------

    def _line_of_sight(self, s_from, s_to):
        if abs(s_to - s_from) < 20:
            return True
        eye, target = self.route.elevation(s_from) + 1.2, self.route.elevation(s_to) + 1.3
        for f in (.1, .2, .3, .4, .5, .6, .7, .8, .9):
            if self.route.elevation(s_from + (s_to - s_from)*f) + .2 > eye + (target - eye)*f:
                return False
        return True

    def visible(self):
        s = self._s(self.ego)
        return [v for v in self._others()
                if abs(self._s(v) - s) <= self.weather.visibility_m and self._line_of_sight(s, self._s(v))]

    def policy_observation(self, visible=None):
        """The observation the model gets, built from the vehicles it can perceive."""
        road = self.raw.road
        everyone = road.vehicles
        if visible is not None:
            road.vehicles = [self.ego] + [v for v in everyone if v in visible]
        try:
            observation = self.raw.observation_type.observe()
            for wrapper in self.observation_wrappers:
                observation = wrapper.observation(observation)
        finally:
            road.vehicles = everyone
        return observation

    # Stepping ---------------------------------------------------------------

    def _recycle(self):
        # Re-enter traffic 300-450 m ahead: beyond the 200 m perception range, and,
        # as in training, never as faster traffic closing in from behind.
        s = self._s(self.ego)
        events = self._event_vehicles()
        for vehicle in self._others():
            if vehicle in events or vehicle.crashed:
                continue
            ahead = self._s(vehicle) - s
            if ahead < -200 or ahead > 600:
                self._relocate(vehicle, s + self.rng.uniform(300, 450))

    def step(self):
        if self.done:
            return
        visible = self._visible = self.visible()
        self.visible_count = len(visible)
        observation = self.policy_observation(visible)
        model_action, _ = self.model.predict(observation, deterministic=True, action_masks=self.env.action_masks())
        model_action = int(model_action)
        action, rule = self._rule(model_action)
        if action != model_action and not self.env.action_masks()[action]:
            action, rule = model_action, ''
        for vehicle in self._others():
            if isinstance(vehicle, IDMVehicle) and self.scene_key == 'city' and vehicle not in self._event_vehicles():
                vehicle.enable_lane_change = not self._in_junction(self._s(vehicle), 15.)
        _, _, terminated, truncated, self.info = self.env.step(action)
        for vehicle in self.raw.road.vehicles:
            self._patch(vehicle)
        if self.event == 'accident':
            # Traffic stops for the wrecks instead of piling into them, so the run shows how the
            # ego handles the accident (as in the retuned scenes). Ego collisions always count.
            for vehicle in self._others():
                vehicle.check_collisions = False
        self.steps += 1
        self.t = self.steps/self.frequency
        ego = self.ego
        if not ego.crashed and ego.speed**2*abs(self.route.lane_curvature(self._s(ego), float(ego.position[1]))) > self.weather.grip*G:
            ego.crashed, terminated, self.reason = True, True, 'Lost grip in a curve'
        self.near_misses += int(bool(self.info['safety/near_miss_event']))
        self.lane_changes += int(bool(self.info.get('safety/completed_lane_change_event', False)))
        self._recycle()
        if terminated or truncated:
            self.done = True
            self.status = 'collision' if ego.crashed else 'completed'
            if ego.crashed and not self.reason:
                self.reason = 'Collision'
        self.frames.append(self._frame(model_action, action, rule))

    def _frame(self, model_action, action, rule):
        ego, route = self.ego, self.route
        s_ego = self._s(ego)
        events = self._event_vehicles()
        vehicles = []
        for vehicle in self.raw.road.vehicles:
            ahead = self._s(vehicle) - s_ego
            if route.loop and abs(ahead) > route.length/2 - 50:
                continue
            if not -220 < ahead < 480:
                continue
            key = self.ids.setdefault(id(vehicle), len(self.ids))
            x, y, z, yaw, pitch, roll = route.pose(self._s(vehicle), float(vehicle.position[1]), float(vehicle.heading))
            role = 0 if vehicle is ego else 2 if vehicle in events else 1
            acceleration = float((vehicle.action or {}).get('acceleration', 0.))
            vehicles.append([key, round(x, 2), round(y, 2), round(z, 2), round(yaw, 4), round(pitch, 4),
                             round(vehicle.speed, 2), int(acceleration < -1. or vehicle.speed < .3),
                             role, int(vehicle.crashed), round(roll, 4)])
        info = getattr(self, 'info', {})
        ttc = float(info.get('safety/ttc_s', math.inf))
        thw = float(info.get('safety/thw_s', math.inf))
        signal = None
        junction = self._next_junction(s_ego + ego.LENGTH/2) if self.scene_key == 'city' else None
        if junction is not None and junction.stop_s - s_ego < 150:
            signal = {'state': light_states(junction.light, self.t)[0], 'distance': round(junction.stop_s - s_ego - ego.LENGTH/2, 1),
                      'turn': junction.turn}
        return {
            't': round(self.t, 2), 'vehicles': vehicles,
            'lights': [light_states(j.light, self.t) for j in route.junctions],
            'ego': {
                's': round(s_ego, 2), 'd': round(float(ego.position[1]), 2), 'speed': round(ego.speed, 2),
                'ttc': round(ttc, 2) if math.isfinite(ttc) else None,
                'thw': round(thw, 2) if math.isfinite(thw) and ego.speed > 1 else None,
                'near_miss': bool(info.get('safety/near_miss', False)),
                'model_action': ACTION_LABELS[model_action], 'action': ACTION_LABELS[action], 'rule': rule,
                'lane': LANES - int(ego.lane_index[2]), 'grade': round(100*route.grade(s_ego), 1),
                'visible': getattr(self, 'visible_count', 0), 'signal': signal,
                'event_active': bool(info.get('scenario/event_active', False)),
            },
            'incident': [[round(self._s(v), 1), round(float(v.position[1]), 2)] for v in events]
            if self.event == 'accident' else None,
            'near_misses': self.near_misses, 'lane_changes': self.lane_changes,
            'status': self.status, 'reason': self.reason,
        }

    def world(self):
        return {'geometry': self.route.geometry(), 'scene': self.scene_key, 'scene_title': self.scene.title,
                'weather': self.weather_key, 'weather_title': self.weather.title,
                'grip': self.weather.grip, 'visibility_m': self.weather.visibility_m,
                'event': self.event, 'guard': self.guard, 'duration_s': self.scene.duration_s, 'frame_dt': 1/self.frequency,
                'light_cycle': [LIGHT_CYCLE, GREEN, AMBER]}

    def close(self):
        self.env.close()


class Session:
    """Runs a Showcase on a background thread; the browser reads frames as they appear."""

    def __init__(self, **options):
        self.showcase = Showcase(**options)
        self.world = self.showcase.world()
        self.lock = threading.Lock()
        self.stopped = False
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.showcase.done and not self.stopped:
                with self.lock:
                    self.showcase.step()
                time.sleep(0)
        except Exception as exc:  # Surface to the browser instead of dying silently.
            self.error = repr(exc)
            raise

    def frames(self, since):
        with self.lock:
            return self.showcase.frames[since:], self.showcase.done

    def stop(self):
        self.stopped = True
        self.thread.join(timeout=5)
        self.showcase.close()
