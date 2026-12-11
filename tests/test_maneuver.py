import json
from pathlib import Path
import numpy as np
import pytest
from sb3_contrib import MaskablePPO
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.masking import PhysicalLaneMask
from safety_aware_driving.maneuver import ManeuverMonitor, encode_maneuver

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/v18_maneuver/training_config.json'


def state(lane=0,target=None,settled=True):
    return dict(lane=('0','1',lane),target=('0','1',lane if target is None else target),
                settled=settled,offset=0.,lateral_velocity=0.,heading_error=0.,width=4.)


def test_dwell_once_reset_and_abort():
    monitor=ManeuverMonitor()
    monitor.reset(state())
    a=state(1,settled=True)
    assert not monitor.step(state(),a,.2)['safety/completed_lane_change_event']
    assert not monitor.step(a,a,.2)['safety/completed_lane_change_event']
    assert monitor.step(a,a,.2)['safety/completed_lane_change_event']
    assert not monitor.step(a,a,.2)['safety/completed_lane_change_event']
    monitor.reset(state())
    monitor.step(state(),state(1,settled=False),.2)
    assert not monitor.step(state(1,settled=False),state(),.2)['safety/completed_lane_change_event']


def test_reversal_and_interrupted_dwell():
    m=ManeuverMonitor(); m.reset(state())
    m.step(state(),state(0,1,False),.2)
    info=m.step(state(0,1,False),state(),.2)
    assert info['safety/unfinished_reversal_event']
    assert info['safety/unfinished_target_change_event']
    m.step(state(),state(1),.4)
    m.step(state(1),state(1,settled=False),.2)
    assert not m.step(state(1),state(1),.4)['safety/completed_lane_change_event']
    assert not m.step(state(1),state(1),.2,crashed=True)['safety/completed_lane_change_event']


def test_feature_signs_bounds():
    s=state(0,1,False);s.update(offset=-2.,lateral_velocity=2.5,heading_error=.2)
    a=encode_maneuver(s)
    assert a[0]>0 and a[1]<0 and a[2]>0 and a[4]==1
    s.update(offset=-100,lateral_velocity=-50)
    assert encode_maneuver(s)[1]==encode_maneuver(s)[2]==-1


def test_only_observation_flag_changed():
    new=json.loads(CONFIG.read_text())
    old=json.loads((ROOT/'configs/v17_sustained_risk/training_config.json').read_text())
    assert new['environment'].pop('maneuver_features') is True
    assert new==old


def test_prefix_dynamics_rewards_masks_preserved():
    config=load_config(CONFIG)
    new=PhysicalLaneMask(make_environment(config,'safety'))
    config.environment.pop('maneuver_features')
    old=PhysicalLaneMask(make_environment(config,'safety'))
    try:
        a,_=new.reset(seed=413);b,_=old.reset(seed=413)
        assert a.shape==(109,)
        assert new.env.risk_config == config.risk
        np.testing.assert_array_equal(a[:104],b)
        for action in [0,2,0,2,1,4,1,1]:
            np.testing.assert_array_equal(new.action_masks(),old.action_masks())
            a,ra,ta,tra,ia=new.step(action);b,rb,tb,trb,ib=old.step(action)
            np.testing.assert_array_equal(a[:104],b)
            assert (ra,ta,tra)==(rb,tb,trb)
            assert ia['safety/reward_components']==ib['safety/reward_components']
            assert new.observation_space.contains(a)
    finally: new.close();old.close()


def test_checkpoint_roundtrip(tmp_path):
    env=PhysicalLaneMask(make_environment(load_config(CONFIG),'safety'))
    try:
        model=MaskablePPO('MlpPolicy',env,device='cpu',n_steps=8,batch_size=8,n_epochs=1,seed=123)
        model.learn(8) # API smoke only, not formal experiment training.
        model.save(tmp_path/'smoke.zip')
        restored=MaskablePPO.load(tmp_path/'smoke.zip',device='cpu')
        obs,_=env.reset(seed=413)
        action,_=restored.predict(obs,action_masks=env.action_masks())
        assert env.action_masks()[int(action)]
    finally: env.close()


@pytest.mark.parametrize('flag', [1,'true'])
def test_flag_type(flag):
    config=load_config(CONFIG); config.environment['maneuver_features']=flag
    with pytest.raises(ValueError): make_environment(config,'safety')
