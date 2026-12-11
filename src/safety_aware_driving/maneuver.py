"""Passive maneuver state/metrics and optional V18 observation extension."""
from math import atan2, cos, pi, sin

import gymnasium as gym
import numpy as np

FEATURES = ('target_lane_delta_over_3', 'target_offset_over_lane_width',
            'lateral_velocity_over_5mps', 'heading_error_over_pi', 'in_progress')
METRIC_VERSION = 'settled-target-0.4m-0.3mps-0.1rad-0.6s-v1'


def maneuver_state(raw):
    ego = raw.vehicle
    lane = raw.road.network.get_lane(ego.target_lane_index)
    longitudinal, lateral = lane.local_coordinates(ego.position)
    error = atan2(sin(ego.heading - lane.heading_at(longitudinal)),
                  cos(ego.heading - lane.heading_at(longitudinal)))
    velocity = float(ego.speed) * sin(error)
    settled = (ego.lane_index == ego.target_lane_index and abs(lateral) <= .4
               and abs(velocity) <= .3 and abs(error) <= .1)
    return dict(lane=ego.lane_index, target=ego.target_lane_index,
                offset=float(lateral), lateral_velocity=velocity, heading_error=error,
                width=float(lane.width_at(longitudinal)), settled=bool(settled))


def encode_maneuver(state):
    return np.asarray([
        np.clip((state['target'][2] - state['lane'][2]) / 3., -1, 1),
        np.clip(state['offset'] / state['width'], -1, 1),
        np.clip(state['lateral_velocity'] / 5., -1, 1),
        state['heading_error'] / pi, float(not state['settled']),
    ], dtype=np.float32)


class ManeuverMonitor:
    """Count settled arrivals, not every nearest-lane-index crossing.

    A different target lane must be settled for 0.6 continuous seconds.
    Aborts back to the last settled lane are not completed lane changes.
    Initial lane is the reset anchor. This is an operational proxy, not a
    safety certificate; target reversals may be legitimate emergency aborts.
    """
    def reset(self, state):
        self.anchor = state['lane']
        self.candidate = None
        self.dwell = 0.
        self.last_direction = 0

    def step(self, before, after, dt, crashed=False):
        target_changed = before['target'] != after['target']
        delta = after['target'][2] - before['target'][2]
        direction = int(np.sign(delta))
        reversal = bool(target_changed and direction and self.last_direction
                        and direction != self.last_direction)
        if target_changed and direction:
            self.last_direction = direction
        complete = False
        if crashed or not after['settled'] or after['lane'] == self.anchor:
            self.candidate, self.dwell = None, 0.
        else:
            if self.candidate != after['lane']:
                self.candidate, self.dwell = after['lane'], 0.
            self.dwell += dt
            if self.dwell >= .6 - 1e-9:
                complete = True
                self.anchor = after['lane']
                self.candidate, self.dwell = None, 0.
        return {
            'safety/completed_lane_change_event': complete,
            'safety/target_lane_change_event': target_changed,
            'safety/unfinished_target_change_event': target_changed and not before['settled'],
            'safety/unfinished_reversal_event': reversal and not before['settled'],
            'safety/maneuver_in_progress': not after['settled'],
            'safety/target_lane_offset_m': after['offset'],
            'safety/lateral_velocity_mps': after['lateral_velocity'],
            'safety/maneuver_metric_version': METRIC_VERSION,
        }


class ManeuverObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        # Preserve the diagnostic access used by the existing risk wrappers.
        self.risk_config = dict(env.get_wrapper_attr('risk_config'))
        original = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([original.low.ravel(), [-1,-1,-1,-1,0]]).astype(np.float32),
            high=np.concatenate([original.high.ravel(), np.ones(5)]).astype(np.float32),
            dtype=np.float32)

    def observation(self, observation):
        return np.concatenate([np.asarray(observation,dtype=np.float32).ravel(),
                               encode_maneuver(maneuver_state(self.unwrapped))])
