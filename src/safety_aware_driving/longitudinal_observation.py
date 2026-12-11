"""V19: expose longitudinal controller state, without changing its actions."""
import gymnasium as gym
import numpy as np

FEATURES = ('target_speed_over_30mps', 'target_minus_speed_over_30mps',
            'last_acceleration_over_20mps2')


def encode_longitudinal(target_speed, speed, acceleration):
    return np.asarray([
        np.clip(target_speed / 30., 0., 1.),
        np.clip((target_speed - speed) / 30., -1., 1.),
        np.clip(acceleration / 20., -1., 1.),
    ], dtype=np.float32)


class LongitudinalObservation(gym.ObservationWrapper):
    """Append three features to the unchanged V18 prefix.

    Acceleration is the last completed policy interval's measured speed change,
    not the next requested actuator command. Reset has no history and uses zero.
    """
    def __init__(self, env):
        super().__init__(env)
        self.risk_config = dict(env.get_wrapper_attr('risk_config'))
        self.last_acceleration = 0.
        original = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([original.low.ravel(), [0,-1,-1]]).astype(np.float32),
            high=np.concatenate([original.high.ravel(), [1,1,1]]).astype(np.float32),
            dtype=np.float32)

    def observation(self, observation):
        ego = self.unwrapped.vehicle
        return np.concatenate([np.asarray(observation,dtype=np.float32).ravel(),
            encode_longitudinal(ego.target_speed, ego.speed, self.last_acceleration)])

    def reset(self, **kwargs):
        self.last_acceleration = 0.
        return super().reset(**kwargs)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        # Update BEFORE encoding the returned state: no one-step lag.
        self.last_acceleration = float(info['safety/acceleration_mps2'])
        ego = self.unwrapped.vehicle
        info['safety/target_speed_mps'] = float(ego.target_speed)
        info['safety/target_speed_error_mps'] = float(ego.target_speed - ego.speed)
        return self.observation(observation), reward, terminated, truncated, info
