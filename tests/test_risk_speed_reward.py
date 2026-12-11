from pathlib import Path
from math import inf
import pytest
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.risk import longitudinal_risk

ROOT = Path(__file__).resolve().parents[1]


def test_v9_only_changes_speed_discount():
    a = load_config(ROOT/'configs/experiment_v7.json')
    b = load_config(ROOT/'configs/experiment_v9.json')
    assert b.reward.pop('risk_speed_discount') == 1.0
    assert a == b


@pytest.mark.parametrize('gap,speed,front,factor', [
    (inf,25,25,1), (100,25,20,1), (37.5,25,25,1),
    (18.75,25,25,.5), (0,25,20,0),
    (37.5,25,0,.5), (18.75,25,0,.25),
    (20,0,0,1),
])
def test_factor_and_component_isolation(gap,speed,front,factor):
    envs = [make_environment(load_config(ROOT/f'configs/experiment_v{v}.json'),'safety') for v in (7,9)]
    try:
        for env in envs:
            env.reset(seed=200)
            env.unwrapped.vehicle.speed = speed
        risk = longitudinal_risk(gap,speed,front)
        assert envs[0]._speed_reward_factor(risk) == 1
        assert envs[1]._speed_reward_factor(risk) == pytest.approx(factor)
        old,new = [e._reward_components(risk,-2,30,False) for e in envs]
        assert new.pop('speed') == pytest.approx(old.pop('speed')*factor)
        assert old == new
    finally:
        for env in envs:
            env.close()


@pytest.mark.parametrize('variant',['safety','baseline'])
def test_live_step_does_not_override_actions_or_baseline(variant):
    envs = [make_environment(load_config(ROOT/f'configs/experiment_v{v}.json'),variant) for v in (7,9)]
    try:
        for env in envs:
            env.reset(seed=412)
        discounted = False
        for action in [1,4,4,1,3,0,1,2]:
            old,new = [env.step(action) for env in envs]
            assert (old[0] == new[0]).all()
            assert old[2:4] == new[2:4]
            factor = new[4]['safety/speed_reward_factor']
            discounted |= factor < 1
            assert new[4]['safety/braking_comfort_factor'] == 1
            a,b = [r[4]['safety/reward_components'] for r in (old,new)]
            for key in a:
                assert b[key] == pytest.approx(a[key]*(factor if key == 'speed' else 1))
            assert new[1] == pytest.approx(sum(b.values()) if variant == 'safety' else old[1])
        assert discounted
    finally:
        for env in envs:
            env.close()


@pytest.mark.parametrize('strength',[-.1,1.1,float('nan')])
def test_invalid_strength(strength):
    config = load_config(ROOT/'configs/experiment_v9.json')
    config.reward['risk_speed_discount'] = strength
    with pytest.raises(ValueError,match='risk_speed_discount'):
        make_environment(config,'safety')
