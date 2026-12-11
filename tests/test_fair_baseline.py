import json

import numpy as np
import pytest

import fair_baseline_experiment as baseline
import final_validation as validation
import masking_experiment as experiment
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment

V21 = experiment.ROOT/'configs/v21_stable_ppo'


def test_baseline_uses_unchanged_v21_config():
    assert baseline.CONFIG_DIR == V21 == validation.CONFIG.parent
    assert baseline.STEPS == 100000


def rollout(variant, actions=(1, 3, 1, 4, 0, 1, 2, 1)):
    env = make_environment(load_config(V21/'training_config.json'), variant)
    try:
        observation, _ = env.reset(seed=204)
        steps = [observation]
        rewards = []
        for action in actions:
            observation, reward, terminated, truncated, info = env.step(action)
            steps.append(observation)
            rewards.append((reward, info['safety/base_reward'], sum(info['safety/reward_components'].values())))
            if terminated or truncated:
                break
        return steps, rewards
    finally:
        env.close()


def test_only_the_training_reward_differs():
    base_obs, base_rewards = rollout('baseline')
    safe_obs, safe_rewards = rollout('safety')
    # Same observations (incl. risk/adjacent/manoeuvre/longitudinal features).
    assert len(base_obs) == len(safe_obs)
    for left, right in zip(base_obs, safe_obs):
        np.testing.assert_array_equal(left, right)
    assert all(reward == default for reward, default, _ in base_rewards)
    assert all(reward == pytest.approx(shaped) for reward, _, shaped in safe_rewards)
    assert any(b[0] != s[0] for b, s in zip(base_rewards, safe_rewards))  # Not a vacuous check.


def test_configure_trains_baseline_into_separate_folder(monkeypatch):
    for name in ('SOURCE', 'MASKED', 'VARIANT', 'LABELS', 'RewardDiagnosticsCallback'):
        monkeypatch.setattr(experiment, name, getattr(experiment, name))
    baseline.configure()
    assert experiment.VARIANT == 'baseline'
    assert experiment.SOURCE == V21
    assert experiment.model_folder('trained', 22) == baseline.MODELS/'baseline'/'seed_22'
    assert experiment.LABELS['trained'] == baseline.LABEL


def test_rejects_model_not_trained_on_baseline_reward(tmp_path, monkeypatch):
    folder = tmp_path/'baseline'/'seed_22'
    folder.mkdir(parents=True)
    (folder/'model.zip').write_bytes(b'model')
    meta = {'reward_variant': 'safety', 'status': 'SUCCEEDED', 'actual_timesteps': 100352,
            'model_sha256': experiment.sha(folder/'model.zip')}
    (folder/'masking_metadata.json').write_text(json.dumps(meta))
    monkeypatch.setattr(baseline, 'MODELS', tmp_path)
    with pytest.raises(ValueError):
        baseline.check_models([22])
    meta['reward_variant'] = 'baseline'
    (folder/'masking_metadata.json').write_text(json.dumps(meta))
    baseline.check_models([22])


def test_arguments_fixed_to_v21_protocol():
    args = baseline.parse_args(['train'])
    assert args.seeds == [22] and args.timesteps == 100000 and args.condition == 'trained'
    assert baseline.parse_args(['evaluate', '--seeds', '11', '33']).policy_seeds == experiment.POLICY_SEEDS
    assert baseline.parse_args(['validate']).seeds == validation.SEEDS
    with pytest.raises(SystemExit):
        baseline.parse_args(['train', '--seeds', '22', '22'])


def test_exact_mcnemar():
    assert baseline.exact_mcnemar(0, 0) == 1.0
    assert baseline.exact_mcnemar(0, 5) == pytest.approx(2/32)
    assert baseline.exact_mcnemar(5, 0) == baseline.exact_mcnemar(0, 5)
    assert baseline.exact_mcnemar(3, 3) == 1.0


def test_paired_counts_only_shared_episodes():
    v21 = [{'k': 1, 'collision': False}, {'k': 2, 'collision': True}, {'k': 3, 'collision': False}]
    v23 = [{'k': 1, 'collision': True}, {'k': 2, 'collision': True}, {'k': 4, 'collision': True}]
    result = baseline.paired(v21, v23, lambda r: r['k'])
    assert result['pairs'] == 2
    assert result['baseline_only_collisions'] == 1 and result['v21_only_collisions'] == 0
