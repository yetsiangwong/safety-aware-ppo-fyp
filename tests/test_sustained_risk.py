import json
from pathlib import Path

import numpy as np
import pytest
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.risk import longitudinal_risk
from safety_aware_driving.risk_response import response_cost, sustained_cost

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/v17_sustained_risk/training_config.json'


@pytest.mark.parametrize('gap,ego,front', [(float('inf'),25,25),(100,25,25),(5,0,0)])
def test_clear_or_stopped_has_no_exposure(gap,ego,front):
    assert sustained_cost(longitudinal_risk(gap,ego,front),-.15,.2) == 0


def test_equal_speed_short_headway_triggers_early():
    risk = longitudinal_risk(10,25,25)
    assert response_cost(risk,risk,0,False,False,-.15,.2) == 0
    assert sustained_cost(risk,-.15,.2) < 0


def test_braking_does_not_erase_residual_risk():
    before = longitudinal_risk(10,25,20)
    after = longitudinal_risk(9,24,20)
    assert response_cost(before,after,-5,False,False,-.15,.2) == 0
    assert -.15 <= sustained_cost(after,-.15,.2) < 0


def test_resolving_risk_reduces_cost_and_time_scaling():
    close = longitudinal_risk(5,25,20)
    better = longitudinal_risk(20,20,20)
    safe = longitudinal_risk(40,20,20)
    assert sustained_cost(close,-.15,.2) < sustained_cost(better,-.15,.2) < 0
    assert sustained_cost(safe,-.15,.2) == 0
    assert sustained_cost(close,-.15,.1) == pytest.approx(sustained_cost(close,-.15,.2)/2)


def test_config_only_replaces_one_term():
    new=json.loads(CONFIG.read_text())
    old=json.loads((ROOT/'configs/v16_adjacent_risk/training_config.json').read_text())
    assert new['reward'].pop('sustained_following_risk') == old['reward'].pop('unresolved_closing_risk') == -.15
    assert new == old


@pytest.mark.parametrize('value', [.1, -.16, float('nan'), float('inf')])
def test_invalid_weight(value):
    config=load_config(CONFIG)
    config.reward['sustained_following_risk']=value
    with pytest.raises(ValueError):
        make_environment(config,'safety')


def test_reject_double_counting():
    config=load_config(CONFIG)
    config.reward['unresolved_closing_risk']=-.15
    with pytest.raises(ValueError):
        make_environment(config,'safety')


@pytest.mark.parametrize('variant', ['safety','baseline'])
def test_dynamics_observations_and_other_rewards_preserved(variant):
    old=make_environment(load_config(ROOT/'configs/v16_adjacent_risk/training_config.json'),variant)
    new=make_environment(load_config(CONFIG),variant)
    try:
        a,_=old.reset(seed=411)
        b,_=new.reset(seed=411)
        np.testing.assert_array_equal(a,b)
        for action in [1,1,4,1,4,1,1]:
            a,ra,ta,tra,ia=old.step(action)
            b,rb,tb,trb,ib=new.step(action)
            np.testing.assert_array_equal(a,b)
            assert (ta,tra)==(tb,trb)
            ca=dict(ia['safety/reward_components'])
            cb=dict(ib['safety/reward_components'])
            removed=ca.pop('unresolved_closing_risk')
            added=cb.pop('sustained_following_risk')
            assert ca==cb
            assert rb == pytest.approx(ra-removed+added if variant=='safety' else ra)
            assert new.observation_space.contains(b)
    finally:
        old.close()
        new.close()
