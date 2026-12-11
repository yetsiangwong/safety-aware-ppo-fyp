import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_checker import check_env
from safety_aware_driving.adjacent_observation import adjacent_features
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.masking import PhysicalLaneMask

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/v16_adjacent_risk/training_config.json'
THRESHOLDS = dict(near_miss_ttc_s=3, safe_headway_s=1.5, min_gap_m=5)


def fake_env(rear_speed=25, reachable=True, empty=False):
    lane = NS(local_coordinates=lambda p: (p[0], p[1]),
              is_reachable_from=lambda p: reachable)
    ego = NS(target_lane_index=('a','b',0), lane_index=('a','b',1),
             position=[0,0], speed=20, LENGTH=5)
    front = NS(position=[25,4], speed=15, LENGTH=5)
    rear = NS(position=[-15,4], speed=rear_speed, LENGTH=5)
    road = NS(network=NS(graph={'a':{'b':[lane,lane]}}, get_lane=lambda t: lane),
              neighbour_vehicles=lambda e,t: (None,None) if empty else (front,rear))
    return NS(vehicle=ego, road=road)


def test_front_rear_and_target_relative_boundary():
    a = adjacent_features(fake_env(), THRESHOLDS)
    np.testing.assert_array_equal(a[:12], np.zeros(12))
    # Front gap=20, closing=5; rear gap=10, closing=5, rear THW=10/25.
    np.testing.assert_allclose(a[12:], [1,1,1,.2,.25,.4,.2,1,.1,.25,.2,.08])
    b = adjacent_features(fake_env(rear_speed=15), THRESHOLDS)
    assert b[21] == 0 and b[22] == 1


def test_missing_and_unreachable():
    a = adjacent_features(fake_env(empty=True), THRESHOLDS)
    np.testing.assert_array_equal(a[12:], [1,0,0,1,0,1,1,0,1,0,1,1])
    assert np.isfinite(a).all()
    assert not adjacent_features(fake_env(reachable=False), THRESHOLDS).any()


def test_only_config_flag_changed():
    new = json.loads(CONFIG.read_text())
    old = json.loads((ROOT/'configs/v15_risk_features/training_config.json').read_text())
    assert new['environment'].pop('adjacent_risk_features') is True
    assert new == old


def test_prefix_rewards_masks_coverage_unchanged():
    config = load_config(CONFIG)
    new = PhysicalLaneMask(make_environment(config, 'safety'))
    config.environment.pop('adjacent_risk_features')
    old = PhysicalLaneMask(make_environment(config, 'safety'))
    try:
        a,_ = new.reset(seed=203)
        b,_ = old.reset(seed=203)
        assert a.shape == (104,)
        np.testing.assert_array_equal(a[:80], b)
        for action in [1,4,1,0,1,3,2]:
            np.testing.assert_array_equal(new.action_masks(), old.action_masks())
            a,ra,ta,tra,ia = new.step(action)
            b,rb,tb,trb,ib = old.step(action)
            np.testing.assert_array_equal(a[:80], b)
            assert (ra,ta,tra) == (rb,tb,trb)
            assert ia['coverage/action'] == ib['coverage/action'] == action
            assert new.observation_space.contains(a)
    finally:
        new.close()
        old.close()


@pytest.mark.parametrize('value', [1, 'true'])
def test_flag_validation(value):
    config = load_config(CONFIG)
    config.environment['adjacent_risk_features'] = value
    with pytest.raises(ValueError):
        make_environment(config, 'safety')


def test_requires_current_risk():
    config = load_config(CONFIG)
    config.environment['explicit_risk_features'] = False
    with pytest.raises(ValueError):
        make_environment(config, 'safety')


def test_checkpoint_roundtrip(tmp_path):
    env = PhysicalLaneMask(make_environment(load_config(CONFIG), 'safety'))
    try:
        check_env(env, warn=True)
        # Eight CPU steps are an API test only, not the long GPU experiment.
        model = MaskablePPO('MlpPolicy', env, device='cpu', n_steps=8,
                            batch_size=8, n_epochs=1, seed=123)
        model.learn(8)
        model.save(tmp_path/'smoke.zip')
        restored = MaskablePPO.load(tmp_path/'smoke.zip', device='cpu')
        obs,_ = env.reset(seed=203)
        action,_ = restored.predict(obs, action_masks=env.action_masks())
        assert env.action_masks()[int(action)]
    finally:
        env.close()
