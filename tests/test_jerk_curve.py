from pathlib import Path
import pytest
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.risk import longitudinal_risk

ROOT = Path(__file__).resolve().parents[1]


def test_v7_curve_in_live_wrapper_and_other_components_unchanged():
    envs = [make_environment(load_config(ROOT / f'configs/experiment_v{v}.json'), 'safety') for v in (6,7)]
    try:
        for env in envs:
            env.reset(seed=200)
        risk = longitudinal_risk(20.,25.,20.)
        for jerk, expected in [(0.,0.), (5.,-.0125), (10.,-.025), (30.,-.075),
                               (60.,-.15), (90.,-.225), (100.,-.25), (1000.,-.25)]:
            for signed in (jerk,-jerk):
                old,new = [e._reward_components(risk,2.,signed,False) for e in envs]
                assert new.pop('jerk') == pytest.approx(expected)
                assert old.pop('jerk') == pytest.approx(-.025*min(jerk/10,1))
                assert old == new
    finally:
        for env in envs:
            env.close()


def test_v7_has_only_jerk_cap_change():
    old=load_config(ROOT/'configs/experiment_v6.json')
    new=load_config(ROOT/'configs/experiment_v7.json')
    assert new.reward.pop('jerk_cost_cap') == 10
    assert old == new


def test_baseline_actions_and_reward_unchanged():
    envs=[make_environment(load_config(ROOT/f'configs/experiment_v{v}.json'),'baseline') for v in (6,7)]
    try:
        for e in envs:
            e.reset(seed=200)
        for action in [3,4,3,4,1]:
            a,b=[e.step(action) for e in envs]
            assert a[1:4] == b[1:4]
            assert (a[0] == b[0]).all()
    finally:
        for e in envs:
            e.close()
