from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.masking import PhysicalLaneMask, physical_lane_mask, policy_distributions, select_action

ROOT = Path(__file__).resolve().parents[1]


def build():
    config = load_config(ROOT/'configs/experiment_v12.json')
    config.environment['vehicles_count'] = 0
    return make_environment(config, 'safety')


def place(env, current, target, lateral=0):
    raw = env.unwrapped
    lane = raw.road.network.get_lane(('0', '1', current))
    raw.vehicle.position = lane.position(100, lateral)
    raw.vehicle.lane_index = ('0', '1', current)
    raw.vehicle.target_lane_index = ('0', '1', target)
    raw.vehicle.lane = lane


@pytest.mark.parametrize('lane,expected', [(0,[False,True,True,True,True]), (1,[True]*5), (3,[True,True,False,True,True])])
def test_boundaries_and_longitudinal_unchanged(lane, expected):
    env = build()
    try:
        env.reset(seed=22)
        place(env,lane,lane)
        for speed_index in (0,6):
            env.unwrapped.vehicle.speed_index = speed_index
            assert physical_lane_mask(env).tolist() == expected
    finally: env.close()


def test_moving_to_edge_uses_target_not_current():
    env = build()
    try:
        env.reset(seed=22)
        place(env,1,0)
        assert 0 in env.unwrapped.get_available_actions()  # upstream current-lane behaviour
        assert not physical_lane_mask(env)[0]
        assert physical_lane_mask(env)[2]
    finally: env.close()


def test_unsafe_executable_lane_remains_available():
    env = build()
    try:
        env.reset(seed=22)
        place(env,1,1)
        # A collocated car in the adjacent lane must not influence the mask.
        from highway_env.vehicle.kinematics import Vehicle
        raw = env.unwrapped
        lane = raw.road.network.get_lane(('0','1',0))
        other = Vehicle(raw.road, lane.position(101,0), heading=0, speed=0)
        raw.road.vehicles.append(other)
        from safety_aware_driving.risk import lane_change_risk
        assert lane_change_risk(raw,0,env.risk_config) == (True,True)
        assert physical_lane_mask(env)[0]
    finally: env.close()


def test_unreachable_lane_excluded():
    env = build()
    try:
        env.reset(seed=22)
        place(env,0,2)
        assert not physical_lane_mask(env)[2]  # lane3 is too far from actual position
    finally: env.close()


def test_posthoc_renormalizes_without_changing_raw_policy():
    class Policy:
        def set_training_mode(self, mode): pass
        def obs_to_tensor(self, obs): return torch.zeros(1,1),False
        def get_distribution(self, tensor):
            return NS(distribution=torch.distributions.Categorical(probs=torch.tensor([[.6,.1,.1,.05,.15]])))
    model = NS(policy=Policy())
    mask = np.array([False, True, True, True, True])
    raw, effective = policy_distributions(model, None, mask, 'posthoc')
    assert raw[0].tolist() == pytest.approx([.6,.1,.1,.05,.15])
    assert effective.probs[0].tolist() == pytest.approx([0,.25,.25,.125,.375])
    assert (effective.sample((200,)) != 0).all()


def test_wrapper_preserves_rewards_observations_and_actions():
    plain, masked = build(),PhysicalLaneMask(build())
    try:
        plain.reset(seed=22)
        masked.reset(seed=22)
        for action in [4,1,3,0,1,2]:
            a,b = plain.step(action), masked.step(action)
            assert np.array_equal(a[0],b[0])
            assert a[1:4] == b[1:4]
            assert a[4]['safety/reward_components'] == b[4]['safety/reward_components']
    finally:
        plain.close()
        masked.close()


def test_maskable_rollout_update_save_reload(tmp_path):
    vec = DummyVecEnv([lambda: Monitor(PhysicalLaneMask(build()))])
    try:
        assert is_masking_supported(vec)
        model = MaskablePPO('MlpPolicy',vec,n_steps=8,batch_size=8,n_epochs=1,seed=22,device='cpu')
        model.learn(16)
        obs = vec.reset()
        masks = get_action_masks(vec)
        action,_ = model.predict(obs,action_masks=masks,deterministic=True)
        assert masks[0,int(action[0])]
        assert np.all(model.rollout_buffer.action_masks[np.arange(8),model.rollout_buffer.actions[:,0].astype(int)] == 1)
        path = tmp_path/'smoke.zip'
        model.save(path)
        restored = MaskablePPO.load(path,device='cpu')
        b,_ = restored.predict(obs,action_masks=masks,deterministic=True)
        assert np.array_equal(action,b)
    finally: vec.close()


def test_select_action_uses_native_maskable_distribution():
    env = PhysicalLaneMask(build())
    try:
        obs,_ = env.reset(seed=22)
        model = MaskablePPO('MlpPolicy',env,n_steps=8,batch_size=8,seed=22,device='cpu')
        mask = env.action_masks()
        expected,_ = model.predict(obs,action_masks=mask,deterministic=True)
        action,info = select_action(model,obs,env,'trained',True)
        assert action == int(expected)
        assert sum(info[f'safety/effective_probability_{label}'] for label in env.unwrapped.action_type.actions.values()) == pytest.approx(1)
    finally: env.close()


def test_same_seed_architecture_and_hyperparameters():
    config = load_config(ROOT/'configs/experiment_v12.json')
    a,b = build(), PhysicalLaneMask(build())
    try:
        plain = PPO('MlpPolicy', a, seed=22, device='cpu', **config.ppo)
        masked = MaskablePPO('MlpPolicy', b, seed=22, device='cpu', **config.ppo)
        for name in ('n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef','vf_coef',
                     'max_grad_norm','normalize_advantage','target_kl','learning_rate'):
            assert getattr(plain,name) == getattr(masked,name)
        assert plain.clip_range(1) == masked.clip_range(1)
        sa,sb = plain.policy.state_dict(),masked.policy.state_dict()
        assert sa.keys() == sb.keys()
        assert all(torch.equal(sa[k],sb[k]) for k in sa)
    finally:
        a.close()
        b.close()


def test_masked_checkpoint_cannot_silently_use_plain_evaluation(tmp_path):
    import json
    from safety_aware_driving.masking import MASK_RULE, checkpoint_uses_mask
    from safety_aware_driving.evaluate import evaluate_model
    model = tmp_path/'model.zip'
    (tmp_path/'masking_metadata.json').write_text(json.dumps({'condition':'trained','mask_rule':MASK_RULE}))
    assert checkpoint_uses_mask(model)
    with pytest.raises(ValueError, match='requires mask_mode'):
        evaluate_model(model,ROOT/'configs/experiment_v12.json','safety',22,[200])


def test_masked_stochastic_evaluation_repeats_with_same_policy_seed(tmp_path):
    import json
    from safety_aware_driving.evaluate import evaluate_model
    config = json.loads((ROOT/'configs/experiment_v12.json').read_text())
    config['environment']['duration'] = 1
    config['environment']['vehicles_count'] = 0
    path = tmp_path/'config.json'
    path.write_text(json.dumps(config))
    env = build()
    try:
        model = PPO('MlpPolicy',env,n_steps=8,batch_size=8,seed=22,device='cpu')
        results = [evaluate_model(tmp_path/'dummy.zip',path,'safety',22,[200],
                    deterministic=False,policy_seed=501,device='cpu',mask_mode='posthoc',loaded_model=model) for _ in range(2)]
        assert results[0][0]['episode_reward'] == results[1][0]['episode_reward']
        assert results[0][0]['invalid_lane_change_requests'] == 0
        assert results[0][0]['reward_total_invalid_lane_change'] == 0
    finally: env.close()
