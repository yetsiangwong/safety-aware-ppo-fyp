from dataclasses import replace
from math import inf
from pathlib import Path

import pytest

from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.risk import longitudinal_risk

ROOT = Path(__file__).resolve().parents[1]
CLEAR = longitudinal_risk(inf, 10, 10)


def build(version=12, variant='safety'):
    config = load_config(ROOT / f'configs/experiment_v{version}.json')
    config.environment['vehicles_count'] = 0
    env = make_environment(config, variant)
    env.reset(seed=22)
    ego = env.unwrapped.vehicle
    ego.speed = ego.target_speed = 10.0
    ego.speed_index = 2
    env._previous_speed = 10.0
    return env


def test_only_one_config_change():
    old = load_config(ROOT / 'configs/experiment_v11.json')
    new = load_config(ROOT / 'configs/experiment_v12.json')
    assert new.reward.pop('clear_acceleration_comfort_factor') == .1
    assert old == new


@pytest.mark.parametrize('variant', ['baseline', 'safety'])
def test_live_progress_relief_and_unchanged_dynamics(variant):
    old, new = build(11, variant), build(12, variant)
    try:
        for action in [3, 1, 1, 1, 4, 1, 0, 1]:
            a, b = old.step(action), new.step(action)
            assert (a[0] == b[0]).all()
            assert a[2:4] == b[2:4]
            ac, bc = (dict(x[4]['safety/reward_components']) for x in (a, b))
            factor = b[4]['safety/clear_acceleration_comfort_factor']
            for name in ('acceleration', 'jerk'):
                assert bc.pop(name) == pytest.approx(ac.pop(name)*factor)
            assert ac == bc
            if variant == 'baseline':
                assert a[1] == b[1]
            if action == 3:
                assert factor == .1
                # At clear 10 m/s, FASTER no longer loses immediately to steady IDLE (.14).
                if variant == 'safety':
                    assert a[1] < .14 < b[1]
            if action in (4, 0):
                assert factor == 1
    finally:
        old.close()
        new.close()


@pytest.mark.parametrize('field,value', [
    ('gap_m', 59.9), ('ttc_s', 5.9), ('thw_s', 2.9),
    ('near_miss', True), ('unsafe_headway', True), ('gap_m', float('nan')),
])
@pytest.mark.parametrize('side', ['before', 'after'])
def test_both_risk_checks_required(field, value, side):
    env = build()
    try:
        risks = {'before': CLEAR, 'after': CLEAR}
        risks[side] = replace(CLEAR, **{field: value})
        assert env._clear_acceleration_factor(**risks, action_label='FASTER', acceleration=1, pre_centered=True) == 1
    finally:
        env.close()


@pytest.mark.parametrize('case', ['braking', 'slower', 'lane', 'crash', 'pre_turn', 'post_turn', 'target_overspeed', 'actual_overspeed'])
def test_no_relief_for_excluded_cases(case):
    env = build()
    try:
        action, accel, centered = 'FASTER', 1, True
        ego = env.unwrapped.vehicle
        if case == 'braking': accel = -1
        if case == 'slower': action = 'SLOWER'
        if case == 'lane': action = 'LANE_LEFT'
        if case == 'crash': ego.crashed = True
        if case == 'pre_turn': centered = False
        if case == 'post_turn': ego.position[1] += 1
        if case == 'target_overspeed': ego.target_speed = 30
        if case == 'actual_overspeed': ego.speed = 26
        assert env._clear_acceleration_factor(CLEAR, CLEAR, action, accel, centered) == 1
    finally:
        env.close()


@pytest.mark.parametrize('value', [-.1, 1.1, float('nan')])
def test_invalid_factor(value):
    config = load_config(ROOT / 'configs/experiment_v12.json')
    config.reward['clear_acceleration_comfort_factor'] = value
    with pytest.raises(ValueError, match='clear_acceleration_comfort_factor'):
        make_environment(config, 'safety')
