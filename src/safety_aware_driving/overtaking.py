"""Optional one-time bonus for completing a useful, safe lane change.

This rewards improved following conditions, not proof of a completed pass.
It never selects or overrides actions.
"""
from typing import Any
from .risk import assess_risk, lane_change_risk, lane_is_unsafe


class UsefulLaneChange:
    def __init__(self):
        self.pending = None
        self.last_bonus_s = float('-inf')
        self.rewarded_vehicles: set[int] = set()

    def before_step(self, env: Any, action: Any, now: float, risk: dict, reward: dict):
        if self.pending is not None:
            return
        ego = env.vehicle
        if ego.lane_index != ego.target_lane_index:
            return
        lane = env.road.network.get_lane(ego.lane_index)
        if abs(lane.local_coordinates(ego.position)[1]) > 0.4:
            return
        if now - self.last_bonus_s < reward.get('useful_change_cooldown_s', 8.0):
            return
        requested, unsafe = lane_change_risk(env, action, risk)
        if not requested or unsafe:
            return
        front, _ = env.road.neighbour_vehicles(ego, ego.lane_index)
        if front is None or id(front) in self.rewarded_vehicles:
            return
        snapshot = assess_risk(env, risk)
        if (snapshot.closing_speed_mps < reward.get('useful_change_min_gain_mps', 2.0)
                or snapshot.gap_m > reward.get('useful_change_max_gap_m', 60.0)):
            return
        start, end, index = ego.lane_index
        direction = -1 if env.action_type.actions[int(action)] == 'LANE_LEFT' else 1
        self.pending = (now, (start, end, index + direction), front, float(front.speed))

    def after_step(self, env: Any, now: float, risk: dict, reward: dict) -> bool:
        if self.pending is None:
            return False
        started, target, old_front, old_speed = self.pending
        ego = env.vehicle
        if (ego.crashed or ego.target_lane_index != target
                or now - started > reward.get('useful_change_timeout_s', 5.0)
                or lane_is_unsafe(env, target, risk)):
            self.pending = None
            return False
        lane = env.road.network.get_lane(target)
        if ego.lane_index != target or abs(lane.local_coordinates(ego.position)[1]) > 0.4:
            return False
        self.pending = None
        front, _ = env.road.neighbour_vehicles(ego, target)
        gain = reward.get('useful_change_min_gain_mps', 2.0)
        if front is old_front or (front is not None and float(front.speed) < old_speed + gain):
            return False
        self.rewarded_vehicles.add(id(old_front))
        self.last_bonus_s = now
        return True
