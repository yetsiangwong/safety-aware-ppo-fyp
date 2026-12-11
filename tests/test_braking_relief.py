from pathlib import Path
import pytest
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.risk import longitudinal_risk

ROOT = Path(__file__).resolve().parents[1]


def test_only_one_config_change():
    old = load_config(ROOT / 'configs/experiment_v7.json')
    new = load_config(ROOT / 'configs/experiment_v8.json')
    assert new.reward.pop('necessary_braking_comfort_factor') == .25
    assert old == new


@pytest.mark.parametrize('gap,front,action,accel,crashed,expected', [
    (20,20,'SLOWER',-2,False,.25),
    (60,0,'SLOWER',-2,False,.25),
    (100,20,'SLOWER',-2,False,1),
    (20,30,'SLOWER',-2,False,1),
    (20,20,'IDLE',-2,False,1),
    (20,20,'FASTER',-2,False,1),
    (20,20,'LANE_RIGHT',-2,False,1),
    (20,20,'SLOWER',0,False,1),
    (20,20,'SLOWER',2,False,1),
    (20,20,'SLOWER',-2,True,1),
])
def test_relief_gates(gap, front, action, accel, crashed, expected):
    env = make_environment(load_config(ROOT / 'configs/experiment_v8.json'), 'safety')
    try:
        risk = longitudinal_risk(gap,25,front)
        assert env._braking_comfort_factor(risk,action,accel,crashed) == expected
    finally:
        env.close()


@pytest.mark.parametrize('variant', ['safety','baseline'])
def test_live_scene_412_and_legacy_rewards(variant):
    envs = [make_environment(load_config(ROOT / f'configs/experiment_v{v}.json'),variant)
            for v in (7,8)]
    try:
        for env in envs:
            env.reset(seed=412)
        for action in [4,4,4,1,3,2]:
            old,new = [env.step(action) for env in envs]
            assert (old[0] == new[0]).all()
            assert old[2:4] == new[2:4]
            factor = new[4]['safety/braking_comfort_factor']
            if action == 4:
                assert factor == .25
            a,b = [result[4]['safety/reward_components'] for result in (old,new)]
            for name in a:
                assert b[name] == pytest.approx(a[name] * (factor if name in ('acceleration','jerk') else 1))
            expected = sum(b.values()) if variant == 'safety' else old[1]
            assert new[1] == pytest.approx(expected)
            assert old[4]['safety/braking_comfort_factor'] == 1
    finally:
        for env in envs:
            env.close()


@pytest.mark.parametrize('factor', [-1,1.1,float('nan')])
def test_invalid_factor(factor):
    config = load_config(ROOT / 'configs/experiment_v8.json')
    config.reward['necessary_braking_comfort_factor'] = factor
    with pytest.raises(ValueError, match='comfort_factor'):
        make_environment(config,'safety')
