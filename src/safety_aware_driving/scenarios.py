"""Scripted test and presentation cases on top of HighwayEnv dense traffic.

Only surrounding vehicles are changed. The ego vehicle is driven by the policy,
and its observations, reward and safety monitor are untouched. Each case maps
to a driver-survey concern in the IR (sudden braking, dangerous lane changes,
stopped traffic, dense slow traffic). Events are applied before the ego step,
so they are visible in the next observation.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
from highway_env.vehicle.behavior import IDMVehicle

EVENT_COLOR = (255, 120, 40)


@dataclass(frozen=True)
class Case:
    title: str
    duration_s: int
    description: str


CASES = {
    'normal': Case('Normal dense traffic', 300,
                   'Five minutes of the trained dense-traffic setting (4 lanes, 60 vehicles). '
                   'No scripted event.'),
    'sudden_brake': Case('Sudden braking ahead', 60,
                         'After 8 s, the vehicle directly ahead (15-50 m) brakes at 6 m/s² to a '
                         'standstill, waits 3 s, then drives on.'),
    'cut_in': Case('Aggressive cut-in', 60,
                   'After 8 s, a vehicle 8-25 m ahead in a neighbouring lane cuts into the ego '
                   'lane 3 m/s slower than the ego.'),
    'stopped_vehicle': Case('Stopped vehicle in lane', 60,
                            'A broken-down vehicle stands still 180 m ahead in the ego lane '
                            'for the whole episode.'),
    'traffic_slowdown': Case('Traffic slowdown', 60,
                             'After 8 s, all traffic 20-300 m ahead slows to 8 m/s in every lane '
                             'for 15 s, then recovers.'),
    'accident': Case('Accident ahead', 60,
                     'Two crashed cars stand still across the ego lane and the next lane about '
                     '220 m ahead for the whole episode; traffic must merge into the open lanes. '
                     'Presentation case, added after the final validation protocol was fixed.'),
}

TRIGGER_STEP = 40  # 8 s at policy_frequency 5.
SEARCH_STEPS = 200  # Give up looking for a suitable vehicle after 40 s.


class ScenarioWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, case: str):
        if case not in CASES:
            raise ValueError(f'Unknown case: {case}')
        super().__init__(env)
        self.case = case

    def reset(self, **kwargs):
        self.steps = 0
        self.trigger_step = None
        self.event_vehicles: list = []
        self.saved: dict = {}
        self.phase = 'waiting'
        self.stopped_at = self.merged_at = self.cut_in_lane = None
        return self.env.reset(**kwargs)

    def step(self, action):
        if self.case != 'normal':
            getattr(self, '_' + self.case)()
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        info['scenario/case'] = self.case
        info['scenario/triggered'] = self.trigger_step is not None
        info['scenario/trigger_step'] = self.trigger_step
        info['scenario/event_active'] = self.phase == 'active'
        return observation, reward, terminated, truncated, info

    # Helpers ---------------------------------------------------------------

    @property
    def _raw(self):
        return self.env.unwrapped

    def _offset(self, vehicle):
        ego = self._raw.vehicle
        lane = self._raw.road.network.get_lane(ego.lane_index)
        return lane.local_coordinates(vehicle.position)[0] - lane.local_coordinates(ego.position)[0]

    def _others(self):
        ego = self._raw.vehicle
        return [v for v in self._raw.road.vehicles if v is not ego and isinstance(v, IDMVehicle)]

    def _start(self, vehicles):
        self.trigger_step = self.steps
        self.event_vehicles = list(vehicles)
        self.phase = 'active'
        for vehicle in self.event_vehicles:
            self.saved[vehicle] = (vehicle.target_speed, vehicle.enable_lane_change)
            vehicle.color = EVENT_COLOR

    def _restore(self):
        for vehicle, (speed, lane_change) in self.saved.items():
            vehicle.target_speed, vehicle.enable_lane_change = speed, lane_change
            vehicle.color = None
        self.phase = 'done'

    def _searching(self):
        return self.phase == 'waiting' and TRIGGER_STEP <= self.steps <= SEARCH_STEPS

    # Cases -----------------------------------------------------------------

    def _sudden_brake(self):
        if self._searching():
            front, _ = self._raw.road.neighbour_vehicles(self._raw.vehicle, self._raw.vehicle.lane_index)
            if isinstance(front, IDMVehicle) and 15 <= self._offset(front) <= 50:
                self._start([front])
                front.target_speed, front.enable_lane_change = 0., False
        elif self.phase == 'active':
            front = self.event_vehicles[0]
            if front.speed < .5:
                self.stopped_at = self.stopped_at or self.steps
                if self.steps - self.stopped_at >= 15:
                    self._restore()

    def _cut_in(self):
        ego = self._raw.vehicle
        if self._searching():
            road, lane_id = ego.lane_index[:2], ego.lane_index[2]
            for vehicle in sorted(self._others(), key=self._offset):
                lane = vehicle.lane_index
                if lane[:2] == road and abs(lane[2] - lane_id) == 1 and 8 <= self._offset(vehicle) <= 25:
                    self._start([vehicle])
                    vehicle.target_lane_index = ego.lane_index
                    vehicle.enable_lane_change = False
                    vehicle.target_speed = max(ego.speed - 3., 10.)
                    self.cut_in_lane = ego.lane_index
                    return
        elif self.phase == 'active':
            vehicle = self.event_vehicles[0]
            if vehicle.lane_index == self.cut_in_lane:
                self.merged_at = self.merged_at or self.steps
                if self.steps - self.merged_at >= 25:
                    self._restore()

    def _stopped_vehicle(self):
        if self.phase != 'waiting':
            return
        raw, ego = self._raw, self._raw.vehicle
        lane = raw.road.network.get_lane(ego.lane_index)
        station = lane.local_coordinates(ego.position)[0] + 180.
        for vehicle in self._others():
            if vehicle.lane_index == ego.lane_index and abs(self._offset(vehicle) - 180.) < 25:
                raw.road.vehicles.remove(vehicle)
        stopped = IDMVehicle(raw.road, lane.position(station, 0), lane.heading_at(station),
                             speed=0., target_lane_index=ego.lane_index, target_speed=0.,
                             enable_lane_change=False)
        raw.road.vehicles.append(stopped)
        self._start([stopped])
        self.saved.clear()  # Stays stopped for the whole episode.

    def _accident(self):
        if self.phase != 'waiting':
            return
        raw, ego = self._raw, self._raw.vehicle
        lane_id = ego.lane_index[2]
        lanes = len(raw.road.network.graph[ego.lane_index[0]][ego.lane_index[1]])
        other = lane_id + 1 if lane_id + 1 < lanes else lane_id - 1
        toward = 1 if other > lane_id else -1
        ego_lane = raw.road.network.get_lane(ego.lane_index)
        station = ego_lane.local_coordinates(ego.position)[0] + 220.
        for vehicle in self._others():
            if vehicle.lane_index[2] in (lane_id, other) and abs(self._offset(vehicle) - 220.) < 30:
                raw.road.vehicles.remove(vehicle)
        wrecks = []
        # One car slewed across into the next lane, the one that hit it stopped at an angle behind.
        for lane_number, ahead, lateral, turn in ((lane_id, 0., 1.*toward, .45*toward), (other, -7., -.6*toward, -.3*toward)):
            index = ego.lane_index[:2] + (lane_number,)
            lane = raw.road.network.get_lane(index)
            wreck = IDMVehicle(raw.road, lane.position(station + ahead, lateral), lane.heading_at(station) + turn,
                               speed=0., target_lane_index=index, target_speed=0., enable_lane_change=False)
            wreck.crashed = True  # Stays put: HighwayEnv brakes crashed vehicles to a stop and skips their driver.
            raw.road.vehicles.append(wreck)
            wrecks.append(wreck)
        self._start(wrecks)
        self.saved.clear()  # Stays for the whole episode.

    def _traffic_slowdown(self):
        if self.phase == 'waiting' and self.steps == TRIGGER_STEP:
            ahead = [v for v in self._others() if 20 <= self._offset(v) <= 300]
            self._start(ahead)
            for vehicle in ahead:
                vehicle.target_speed = min(vehicle.target_speed, 8.)
        elif self.phase == 'active' and self.steps - self.trigger_step >= 75:
            self._restore()
