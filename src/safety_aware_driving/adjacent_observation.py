"""V16 privileged, action-target-relative lane risk observations (not a shield)."""
from math import inf

import gymnasium as gym
import numpy as np

from .risk import longitudinal_risk
from .risk_observation import encode_risk

SIDE_FEATURES = ('reachable', 'unsafe',
                 'front_present', 'front_gap_over_100m', 'front_closing_over_20mps',
                 'front_ttc_over_10s', 'front_thw_over_5s',
                 'rear_present', 'rear_gap_over_100m', 'rear_closing_over_20mps',
                 'rear_ttc_over_10s', 'rear_thw_over_5s')
FEATURES = tuple(f'{side}_{name}' for side in ('left', 'right') for name in SIDE_FEATURES)


def adjacent_features(raw, thresholds):
    ego = raw.vehicle
    start, end, index = ego.target_lane_index
    result = []
    for offset in (-1, 1):
        candidate = index + offset
        # Unavailable side: all zero; reachable flag disambiguates from traffic.
        if not 0 <= candidate < len(raw.road.network.graph[start][end]):
            result.extend([0.] * len(SIDE_FEATURES))
            continue
        target = (start, end, candidate)
        lane = raw.road.network.get_lane(target)
        if not lane.is_reachable_from(ego.position):
            result.extend([0.] * len(SIDE_FEATURES))
            continue
        front, rear = raw.road.neighbour_vehicles(ego, target)
        ego_s = lane.local_coordinates(ego.position)[0]
        risks = []
        for other, ahead in ((front, True), (rear, False)):
            gap, follower_speed, leader_speed = inf, ego.speed, ego.speed
            if other is not None:
                other_s = lane.local_coordinates(other.position)[0]
                distance = other_s - ego_s if ahead else ego_s - other_s
                gap = distance - .5 * (float(ego.LENGTH) + float(other.LENGTH))
                follower_speed, leader_speed = ((ego.speed, other.speed) if ahead
                                                else (other.speed, ego.speed))
            risks.append(longitudinal_risk(
                gap, follower_speed, leader_speed,
                near_miss_ttc_s=thresholds['near_miss_ttc_s'],
                safe_headway_s=thresholds['safe_headway_s'],
                min_gap_m=thresholds['min_gap_m']))
        unsafe = any(r.near_miss or r.unsafe_headway for r in risks)
        result.extend([1., float(unsafe), *encode_risk(risks[0]), *encode_risk(risks[1])])
    return np.asarray(result, dtype=np.float32)


class AdjacentRiskObservation(gym.ObservationWrapper):
    """Append left then right features without changing dynamics/rewards/actions."""
    def __init__(self, env, risk_config):
        super().__init__(env)
        self.risk_config = dict(risk_config)
        original = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([original.low.ravel(), np.zeros(len(FEATURES))]).astype(np.float32),
            high=np.concatenate([original.high.ravel(), np.ones(len(FEATURES))]).astype(np.float32),
            dtype=np.float32)

    def observation(self, observation):
        return np.concatenate([np.asarray(observation, dtype=np.float32).ravel(),
                               adjacent_features(self.unwrapped, self.risk_config)])
