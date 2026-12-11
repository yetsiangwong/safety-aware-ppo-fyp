from pathlib import Path

import pytest

from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('variant', ['baseline', 'safety'])
def test_low_speed_action_can_brake_below_old_floor(variant):
    config = load_config(ROOT / 'configs/experiment_v4.json')
    # Remove traffic to isolate controllability rather than collision effects.
    config.environment.update(vehicles_count=0, duration=15)
    env = make_environment(config, variant)
    try:
        env.reset(seed=11)
        for _ in range(40):
            _, _, terminated, truncated, _ = env.step(4)
            assert not terminated and not truncated
        assert env.unwrapped.vehicle.target_speed == 0.0
        assert env.unwrapped.vehicle.speed < 1.0
        assert not env.unwrapped.vehicle.crashed
    finally:
        env.close()


def test_v4_changes_only_target_speed_grid():
    old = load_config(ROOT / 'configs/experiment_v3.json')
    new = load_config(ROOT / 'configs/experiment_v4.json')
    assert new.environment['action'].pop('target_speeds') == [0, 5, 10, 15, 20, 25, 30]
    assert old == new
