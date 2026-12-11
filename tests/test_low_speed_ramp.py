from pathlib import Path
from math import inf
import pytest
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.risk import longitudinal_risk

ROOT = Path(__file__).resolve().parents[1]

def test_only_one_config_change():
    a = load_config(ROOT/'configs/experiment_v9.json')
    b = load_config(ROOT/'configs/experiment_v10.json')
    assert b.reward.pop('low_speed_ramp') == 1
    assert a == b

@pytest.mark.parametrize('speed,expected', [(0,0),(5,.07),(10,.14),(15,.21),(20,.28),(25,.35),(30,.175),(35,0)])
def test_curve_and_unchanged_other_components(speed,expected):
    envs = [make_environment(load_config(ROOT/f'configs/experiment_v{v}.json'),'safety') for v in (9,10)]
    try:
        for env in envs:
            env.reset(seed=200)
            env.unwrapped.vehicle.speed = speed
        risk = longitudinal_risk(inf,speed,speed)
        a,b = [e._reward_components(risk,2,10,False) for e in envs]
        assert b.pop('speed') == pytest.approx(expected)
        a.pop('speed')
        assert a == b
        if speed:
            risky = longitudinal_risk(speed*.75,speed,speed)
            assert envs[1]._reward_components(risky,2,10,False)['speed'] == pytest.approx(expected*.5)
    finally:
        for env in envs: env.close()

@pytest.mark.parametrize('variant',['baseline','safety'])
def test_live_dynamics_unchanged(variant):
    envs = [make_environment(load_config(ROOT/f'configs/experiment_v{v}.json'),variant) for v in (9,10)]
    try:
        for e in envs: e.reset(seed=200)
        changed = False
        for action in [4]*10+[3]*5+[0,1,2]:
            a,b = [e.step(action) for e in envs]
            assert (a[0] == b[0]).all()
            assert a[2:4] == b[2:4]
            if variant == 'baseline': assert a[1] == b[1]
            else:
                changed |= b[1] > a[1]
                delta = b[4]['safety/reward_components']['speed'] - a[4]['safety/reward_components']['speed']
                assert b[1]-a[1] == pytest.approx(delta)
        if variant == 'safety': assert changed
    finally:
        for e in envs: e.close()

@pytest.mark.parametrize('value',[-1,2,float('nan')])
def test_bad_ramp_rejected(value):
    config=load_config(ROOT/'configs/experiment_v10.json')
    config.reward['low_speed_ramp']=value
    with pytest.raises(ValueError,match='low_speed_ramp'):
        make_environment(config,'safety')
