import json
from pathlib import Path

from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/v22_v19_reward_stable_ppo/training_config.json'
V20_TERMS = ('braking_response_deficit', 'unsafe_corridor_exposure')


def test_v21_ppo_with_v19_rewards():
    new = json.loads(CONFIG.read_text())
    v19 = json.loads((ROOT/'configs/v19_longitudinal/training_config.json').read_text())
    v21 = json.loads((ROOT/'configs/v21_stable_ppo/training_config.json').read_text())
    assert new['ppo'] == v21['ppo']
    assert {k: v for k, v in new.items() if k != 'ppo'} == {k: v for k, v in v19.items() if k != 'ppo'}
    for name in V20_TERMS:
        assert v21['reward'].pop(name) == -.15
    assert new == v21  # The only V21 difference is the two V20 reward terms.


def reward_components(path):
    env = make_environment(load_config(path), 'safety')
    try:
        env.reset(seed=204)
        return set(env.step(1)[-1]['safety/reward_components'])
    finally:
        env.close()


def test_v20_reward_terms_never_computed():
    v21 = reward_components(ROOT/'configs/v21_stable_ppo/training_config.json')
    assert set(V20_TERMS) <= v21  # Guards against a vacuous check below.
    assert reward_components(CONFIG) == v21 - set(V20_TERMS)
