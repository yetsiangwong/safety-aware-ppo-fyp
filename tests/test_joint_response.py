import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from sb3_contrib import MaskablePPO
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.masking import PhysicalLaneMask
from safety_aware_driving.risk import assess_risk, longitudinal_risk
from safety_aware_driving.risk_response import severity
from safety_aware_driving.joint_response import (
    braking_deficit_cost, corridor_exposure_cost, lateral_corridor,
    lateral_escape_in_time, safe_lateral_escape)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/v20_joint_response/training_config.json'


def test_early_braking_and_insufficient_response():
    risk = longitudinal_risk(10,20,18)
    idle, required = braking_deficit_cost(risk,0,False,False,-.15,.2,5)
    weak, _ = braking_deficit_cost(risk,required/2,False,False,-.15,.2,5)
    enough, _ = braking_deficit_cost(risk,required,False,False,-.15,.2,5)
    assert -.15 <= idle < weak < enough == 0
    assert required == .5
    close = longitudinal_risk(1,20,18)
    cost, required = braking_deficit_cost(close,.5,False,False,-.15,.2,5)
    assert cost < 0 and required == 4  # One weak response no longer suffices.


@pytest.mark.parametrize('risk', [longitudinal_risk(float('inf'),20,20),
    longitudinal_risk(100,20,18), longitudinal_risk(5,0,0),
    longitudinal_risk(5,15,20)])
def test_no_response_cost_when_not_approaching_risk(risk):
    assert braking_deficit_cost(risk,0,False,False,-.15,.2,5) == (0,0)


def test_escape_crash_cap_and_time_scaling():
    r = longitudinal_risk(.1,30,10)
    assert braking_deficit_cost(r,0,True,False,-.15,.2,5)[0] == 0
    cost, required = braking_deficit_cost(r,100,True,True,-.15,.2,5)
    assert cost < 0 and required == 5
    assert braking_deficit_cost(r,0,False,False,-.15,.1,5)[0] == pytest.approx(cost/2)


def fake_raw(current=2, target=2, y=8., reachable=True):
    lanes = [NS(local_coordinates=lambda p,i=i: (p[0],p[1]-4*i),
                heading_at=lambda s:0.,width_at=lambda s:4.,
                is_reachable_from=lambda p:reachable) for i in range(4)]
    return NS(vehicle=NS(lane_index=('0','1',current),target_lane_index=('0','1',target),
                         position=[0.,y],heading=0.,speed=20.),
              road=NS(network=NS(graph={'0':{'1':lanes}},get_lane=lambda idx:lanes[idx[2]])),
              action_type=NS(actions={0:'LANE_LEFT',1:'IDLE',2:'LANE_RIGHT',3:'FASTER',4:'SLOWER'}))


def test_intermediate_lane_not_just_destination(monkeypatch):
    monkeypatch.setattr('safety_aware_driving.joint_response.lane_is_unsafe',
                        lambda raw,lane,t:lane[2]==1)
    raw = fake_raw(current=2,target=1,y=7.65)
    result = lateral_corridor(raw,{},0) # Extends unfinished left maneuver to lane0.
    assert result['target'][2] == 0
    assert result['lanes'] == [1,0] and result['unsafe_lanes'] == [1]
    assert raw.vehicle.target_lane_index[2] == 1 # Assessment must not change action/state.


def test_ongoing_risk_survives_idle_and_arrival(monkeypatch):
    monkeypatch.setattr('safety_aware_driving.joint_response.lane_is_unsafe',lambda *a:True)
    before=lateral_corridor(fake_raw(),{},0)
    ongoing=lateral_corridor(fake_raw(target=1,y=7.),{},1)
    inside=lateral_corridor(fake_raw(current=1,target=1,y=5.),{},1)
    settled=lateral_corridor(fake_raw(current=1,target=1,y=4.),{},1)
    assert before['unsafe'] and ongoing['unsafe'] and inside['unsafe']
    assert not settled['unsafe']
    assert corridor_exposure_cost(before,ongoing,-.15,.2) == -.15
    assert corridor_exposure_cost(ongoing,inside,-.15,.1) == -.075
    assert corridor_exposure_cost(settled,settled,-.15,.2) == 0


def test_safe_escape_and_invalid_request(monkeypatch):
    monkeypatch.setattr('safety_aware_driving.joint_response.lane_is_unsafe',lambda *a:False)
    before=lateral_corridor(fake_raw(),{},0)
    after=lateral_corridor(fake_raw(target=1,y=7.),{},1)
    assert safe_lateral_escape(before,after)
    assert not safe_lateral_escape(before,dict(after,unsafe=True))
    boundary=lateral_corridor(fake_raw(current=0,target=0,y=0.),{},0)
    assert not boundary['active'] and boundary['target'][2] == 0
    blocked=lateral_corridor(fake_raw(reachable=False),{},0)
    assert not blocked['active']


def test_lateral_escape_must_clear_before_ttc():
    slow_ttc = longitudinal_risk(20,25,20)    # TTC 4 s
    fast_ttc = longitudinal_risk(2,25,20)     # TTC 0.4 s
    assert lateral_escape_in_time(1.,2.,fast_ttc,.2,2.) # Already clear.
    assert lateral_escape_in_time(.5,1.,slow_ttc,.2,2.) # 0.4 s to clear < 3.8 s.
    assert not lateral_escape_in_time(.5,1.,fast_ttc,.2,2.)
    # Toward the conflicting lane's centre (e.g. already inside it) is not escape.
    assert not lateral_escape_in_time(1.,.5,slow_ttc,.2,2.)
    assert not lateral_escape_in_time(1.,1.,slow_ttc,.2,2.)


def test_real_env_costs_bounded_and_braking_ranked_above_faster():
    """Branch the same risky state: SLOWER must never cost more than FASTER."""
    env=make_environment(load_config(CONFIG),'safety')
    try:
        rng=np.random.default_rng(0); compared=0
        for seed in range(30):
            env.reset(seed=seed); done=False
            while not done and compared<15:
                if severity(assess_risk(env.unwrapped,env.get_wrapper_attr('risk_config')))>0:
                    costs={}
                    for action in (3,4):  # FASTER, SLOWER
                        branch=copy.deepcopy(env)
                        _,_,_,_,info=branch.step(action)
                        costs[action]=info['safety/reward_components']['braking_response_deficit']
                        branch.close()
                    assert costs[4]>=costs[3]
                    compared+=1
                _,_,t,tr,info=env.step(int(rng.integers(5)))
                done=t or tr
                parts=info['safety/reward_components']
                for name in ('braking_response_deficit','unsafe_corridor_exposure'):
                    assert -.15-1e-9<=parts[name]<=0
            if compared>=15:break
        assert compared>=5
    finally:env.close()


def test_config_has_only_two_added_weights():
    new=json.loads(CONFIG.read_text())
    old=json.loads((ROOT/'configs/v19_longitudinal/training_config.json').read_text())
    for name in ('braking_response_deficit','unsafe_corridor_exposure'):
        assert new['reward'].pop(name) == -.15
    assert new == old


@pytest.mark.parametrize('name',['braking_response_deficit','unsafe_corridor_exposure'])
@pytest.mark.parametrize('value',[.1,-.16,float('nan'),float('inf')])
def test_weight_validation(name,value):
    config=load_config(CONFIG);config.reward[name]=value
    with pytest.raises(ValueError):make_environment(config,'safety')


@pytest.mark.parametrize('variant',['safety','baseline'])
def test_observations_dynamics_masks_old_components_preserved(variant):
    new=PhysicalLaneMask(make_environment(load_config(CONFIG),variant))
    old=PhysicalLaneMask(make_environment(load_config(ROOT/'configs/v19_longitudinal/training_config.json'),variant))
    try:
        a,_=new.reset(seed=411);b,_=old.reset(seed=411)
        np.testing.assert_array_equal(a,b)
        for action in [1,4,1,0,0,2,1,4]:
            np.testing.assert_array_equal(new.action_masks(),old.action_masks())
            a,ra,ta,tra,ia=new.step(action);b,rb,tb,trb,ib=old.step(action)
            np.testing.assert_array_equal(a,b)
            assert (ta,tra)==(tb,trb)
            parts=dict(ia['safety/reward_components'])
            extra=sum(parts.pop(k) for k in ('braking_response_deficit','unsafe_corridor_exposure'))
            assert parts == ib['safety/reward_components']
            assert ra == pytest.approx(rb+extra if variant=='safety' else rb)
            assert new.observation_space.contains(a)
            if ta or tra:break
    finally:new.close();old.close()


def test_maskable_api_roundtrip(tmp_path):
    env=PhysicalLaneMask(make_environment(load_config(CONFIG),'safety'))
    try:
        model=MaskablePPO('MlpPolicy',env,device='cpu',n_steps=8,batch_size=8,n_epochs=1,seed=123)
        model.learn(8) # API-only smoke; not formal experiment training.
        model.save(tmp_path/'smoke.zip')
        restored=MaskablePPO.load(tmp_path/'smoke.zip',device='cpu')
        obs,_=env.reset(seed=411)
        action,_=restored.predict(obs,action_masks=env.action_masks())
        assert env.action_masks()[int(action)]
    finally:env.close()
