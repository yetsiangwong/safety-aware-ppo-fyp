"""V15 explicit current-lane risk features; no action or reward changes."""
from math import isfinite
import gymnasium as gym
import numpy as np
from .risk import assess_risk

FEATURES = ('front_present', 'gap_over_100m', 'closing_over_20mps',
            'ttc_over_10s', 'thw_over_5s')


def encode_risk(risk):
    present = isfinite(risk.gap_m)
    return np.asarray([
        float(present), min(max(risk.gap_m / 100.0, 0.0), 1.0),
        min(max(risk.closing_speed_mps / 20.0, 0.0), 1.0),
        min(max(risk.ttc_s / 10.0, 0.0), 1.0),
        min(max(risk.thw_s / 5.0, 0.0), 1.0),
    ], dtype=np.float32)


class ExplicitRiskObservation(gym.ObservationWrapper):
    """Original kinematics flattened unchanged, then five bounded features.

    Uses the simulator's nearest current-lane front vehicle (privileged state),
    just like the reward monitor. Not sensor-realistic deployment perception.
    Presence distinguishes no front vehicle from large/clipped headway.
    """
    def __init__(self, env, risk_config):
        super().__init__(env)
        self.risk_config = dict(risk_config)
        original = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([original.low.ravel(), np.zeros(5)]).astype(np.float32),
            high=np.concatenate([original.high.ravel(), np.ones(5)]).astype(np.float32),
            dtype=np.float32,
        )

    def observation(self, observation):
        risk = assess_risk(self.unwrapped, self.risk_config)
        return np.concatenate([np.asarray(observation, dtype=np.float32).ravel(),
                               encode_risk(risk)])

    def step(self, action):
        # Pre-action measurements allow meaningful action/coverage counts.
        risk = assess_risk(self.unwrapped, self.risk_config)
        observation, reward, terminated, truncated, info = super().step(action)
        info['coverage/pre_gap_m'] = risk.gap_m
        info['coverage/pre_ttc_s'] = risk.ttc_s
        info['coverage/pre_thw_s'] = risk.thw_s
        info['coverage/pre_closing_mps'] = risk.closing_speed_mps
        info['coverage/action'] = int(action)
        return observation, reward, terminated, truncated, info
