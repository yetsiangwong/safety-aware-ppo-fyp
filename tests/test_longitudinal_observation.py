import json
from pathlib import Path
import numpy as np
import pytest
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_checker import check_env
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.masking import PhysicalLaneMask
from safety_aware_driving.longitudinal_observation import encode_longitudinal

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/v19_longitudinal/training_config.json'


def test_signs_and_clipping():
    np.testing.assert_allclose(encode_longitudinal(15,25,-10), [.5,-1/3,-.5])
    np.testing.assert_allclose(encode_longitudinal(30,25,5), [1,1/6,.25])
    np.testing.assert_array_equal(encode_longitudinal(100,-100,100), [1,1,1])
    np.testing.assert_array_equal(encode_longitudinal(0,100,-100), [0,-1,-1])


def test_only_config_flag_changed():
    new=json.loads(CONFIG.read_text())
    old=json.loads((ROOT/'configs/v18_maneuver/training_config.json').read_text())
    assert new['environment'].pop('longitudinal_features') is True
    assert new == old


def test_prefix_rewards_masks_acceleration_and_reset():
    config=load_config(CONFIG)
    new=PhysicalLaneMask(make_environment(config,'safety'))
    config.environment.pop('longitudinal_features')
    old=PhysicalLaneMask(make_environment(config,'safety'))
    try:
        a,_=new.reset(seed=411); b,_=old.reset(seed=411)
        assert a.shape == (112,) and a[-1] == 0
        np.testing.assert_array_equal(a[:109],b)
        for action in [4,1,3,4,0,2,1]:
            np.testing.assert_array_equal(new.action_masks(),old.action_masks())
            before_speed=new.unwrapped.vehicle.speed
            a,ra,ta,tra,ia=new.step(action)
            b,rb,tb,trb,ib=old.step(action)
            np.testing.assert_array_equal(a[:109],b)
            assert (ra,ta,tra)==(rb,tb,trb)
            assert ia['safety/reward_components']==ib['safety/reward_components']
            accel=(new.unwrapped.vehicle.speed-before_speed)*5
            assert a[-1] == pytest.approx(np.clip(accel/20,-1,1),abs=1e-7)
            assert new.observation_space.contains(a)
        obs,_=new.reset(seed=411)
        assert obs[-1]==0
    finally:
        new.close();old.close()


def test_same_physics_different_targets_now_distinguishable():
    env=make_environment(load_config(CONFIG),'safety')
    try:
        obs,_=env.reset(seed=411)
        ego=env.unwrapped.vehicle
        ego.target_speed=15
        a=env.observation(obs[:109])
        ego.target_speed=30
        b=env.observation(obs[:109])
        np.testing.assert_array_equal(a[:109],b[:109])
        assert a[-3]!=b[-3] and a[-2]!=b[-2]
        assert a[-1]==b[-1]==0
    finally: env.close()


@pytest.mark.parametrize('flag',[1,'true'])
def test_flag_type(flag):
    config=load_config(CONFIG);config.environment['longitudinal_features']=flag
    with pytest.raises(ValueError):make_environment(config,'safety')


def test_requires_maneuver():
    config=load_config(CONFIG);config.environment['maneuver_features']=False
    with pytest.raises(ValueError):make_environment(config,'safety')


def test_checkpoint_roundtrip(tmp_path):
    env=PhysicalLaneMask(make_environment(load_config(CONFIG),'safety'))
    try:
        check_env(env,warn=True)
        model=MaskablePPO('MlpPolicy',env,device='cpu',n_steps=8,batch_size=8,n_epochs=1,seed=123)
        model.learn(8) # Eight-step API smoke, not a formal training experiment.
        model.save(tmp_path/'smoke.zip')
        restored=MaskablePPO.load(tmp_path/'smoke.zip',device='cpu')
        obs,_=env.reset(seed=411)
        action,_=restored.predict(obs,action_masks=env.action_masks())
        assert env.action_masks()[int(action)]
    finally:env.close()
