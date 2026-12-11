import json
from pathlib import Path

from sb3_contrib import MaskablePPO
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.masking import PhysicalLaneMask

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/v21_stable_ppo/training_config.json'
STABLE = dict(learning_rate=1e-4, n_steps=2048, batch_size=128, target_kl=.02)


def test_only_ppo_update_size_changes_from_v20():
    new = json.loads(CONFIG.read_text())
    old = json.loads((ROOT/'configs/v20_joint_response/training_config.json').read_text())
    for name, value in STABLE.items():
        assert new['ppo'].pop(name) == value
        old['ppo'].pop(name, None)
    assert new == old
    assert 2048 % 128 == 0  # Whole minibatches per rollout.


def test_budget_rounds_to_same_actual_steps_as_v20():
    n = STABLE['n_steps']
    assert ((100000 + n - 1)//n)*n == 100352


def test_target_kl_accepted_by_maskable_ppo(tmp_path):
    config = load_config(CONFIG)
    kwargs = dict(config.ppo, n_steps=16, batch_size=8)  # API smoke only.
    env = PhysicalLaneMask(make_environment(config, 'safety'))
    try:
        model = MaskablePPO('MlpPolicy', env, device='cpu', seed=123, **kwargs)
        assert model.target_kl == .02 and model.learning_rate == 1e-4
        model.learn(16)
        model.save(tmp_path/'smoke.zip')
        assert MaskablePPO.load(tmp_path/'smoke.zip', device='cpu').target_kl == .02
    finally:
        env.close()
