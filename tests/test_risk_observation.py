import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_checker import check_env
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.masking import PhysicalLaneMask
from safety_aware_driving.risk import longitudinal_risk
from safety_aware_driving.risk_observation import encode_risk
from risk_features_experiment import CoverageCallback

ROOT = Path(__file__).resolve().parents[1]


def test_features_finite_and_no_front_flag():
    empty = encode_risk(longitudinal_risk(float('inf'), 20, 20))
    np.testing.assert_array_equal(empty, [0,1,0,1,1])
    close = encode_risk(longitudinal_risk(10,20,15))
    np.testing.assert_allclose(close, [1,.1,.25,.2,.1])
    stopped = encode_risk(longitudinal_risk(0,0,0))
    assert np.isfinite(stopped).all()
    assert np.all((stopped >= 0) & (stopped <= 1))


def test_only_observation_config_changed():
    old = json.loads((ROOT/'configs/v14_risk_response/training_config.json').read_text())
    new = json.loads((ROOT/'configs/v15_risk_features/training_config.json').read_text())
    assert new['environment'].pop('explicit_risk_features') is True
    assert new == old


def test_original_observation_and_rewards_preserved():
    config = load_config(ROOT/'configs/v15_risk_features/training_config.json')
    new = make_environment(config, 'safety')
    config.environment.pop('explicit_risk_features')
    old = make_environment(config, 'safety')
    try:
        a,_ = new.reset(seed=406)
        b,_ = old.reset(seed=406)
        assert a.shape == (80,)
        np.testing.assert_array_equal(a[:75], b.ravel())
        for action in [1,4,1,0,1,3]:
            a,ra,ta,tra,info = new.step(action)
            b,rb,tb,trb,_ = old.step(action)
            np.testing.assert_array_equal(a[:75], b.ravel())
            assert (ra,ta,tra) == (rb,tb,trb)
            assert new.observation_space.contains(a)
            assert info['coverage/action'] == action
    finally:
        old.close()
        new.close()


def test_env_and_maskable_checkpoint_roundtrip(tmp_path):
    env = PhysicalLaneMask(make_environment(load_config(ROOT/'configs/v15_risk_features/training_config.json'), 'safety'))
    try:
        check_env(env, warn=True)
        # Tiny API smoke test, not an experiment or useful trained model.
        model = MaskablePPO('MlpPolicy', env, device='cpu', n_steps=8,
                            batch_size=8, n_epochs=1, seed=123)
        model.learn(8)
        model.save(tmp_path/'smoke.zip')
        restored = MaskablePPO.load(tmp_path/'smoke.zip', device='cpu')
        obs,_ = env.reset(seed=10)
        action,_ = restored.predict(obs, action_masks=env.action_masks())
        assert env.action_masks()[int(action)]
    finally:
        env.close()


def test_coverage_counts(tmp_path):
    cb = CoverageCallback()
    cb.model = SimpleNamespace(tensorboard_log=str(tmp_path/'tensorboard'))
    cb._on_training_start()
    cb.n_calls = 1
    cb.locals = dict(infos=[{'coverage/pre_ttc_s':2., 'coverage/pre_thw_s':.5,
        'coverage/pre_closing_mps':4., 'coverage/pre_gap_m':4.,
        'coverage/action':1, 'crashed':True}], dones=[True])
    assert cb._on_step()
    cb._on_training_end()
    data = json.loads((tmp_path/'training_coverage.json').read_text())
    assert data['steps'] == data['episodes'] == data['collision_episodes'] == 1
    assert data['closing_risk_steps'] == data['ttc_below_3_steps'] == 1
    assert data['risky_action_counts']['1'] == 1
