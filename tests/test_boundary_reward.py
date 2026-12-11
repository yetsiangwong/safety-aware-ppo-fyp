from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from safety_aware_driving.risk import boundary_lane_request
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('target,action,expected', [
    (0,0,True), (3,2,True), (0,2,False), (3,0,False),
    (1,0,False), (1,2,False), (0,1,False), (3,4,False), (3,3,False)])
def test_boundary_detection(target, action, expected):
    env = NS(vehicle=NS(target_lane_index=('a','b',target)),
             action_type=NS(actions={0:'LANE_LEFT',1:'IDLE',2:'LANE_RIGHT',3:'FASTER',4:'SLOWER'}),
             road=NS(network=NS(graph={'a':{'b':[None]*4}})))
    assert boundary_lane_request(env,action) is expected


@pytest.mark.parametrize('variant', ['baseline','safety'])
def test_live_boundary_penalty_and_old_config_compatibility(variant):
    configs = [load_config(ROOT/f'configs/experiment_v{v}.json') for v in (5,6)]
    for config in configs:
        config.environment['vehicles_count'] = 0
    envs = [make_environment(c,variant) for c in configs]
    try:
        for env in envs:
            env.reset(seed=200)
            # Isolate controller behaviour on the leftmost lane.
            ego = env.unwrapped.vehicle
            index = ('0','1',0)
            lane = env.unwrapped.road.network.get_lane(index)
            ego.position = lane.position(100.,0.)
            ego.lane_index = ego.target_lane_index = index
            ego.lane = lane
            env._previous_lane = index
        for action in [0,0,1,4,3,2]:
            a,b = [env.step(action) for env in envs]
            invalid = action == 0
            assert b[4]['safety/invalid_lane_change_request'] == invalid
            assert b[4]['safety/reward_components']['invalid_lane_change'] == (-.05 if invalid else 0.)
            assert 'invalid_lane_change' not in a[4]['safety/reward_components']
            assert b[1]-a[1] == pytest.approx(-.05 if invalid and variant == 'safety' else 0.)
            assert (a[0] == b[0]).all()  # reward changes do not override actions
    finally:
        for env in envs:
            env.close()


def test_only_one_config_change():
    a=load_config(ROOT/'configs/experiment_v5.json')
    b=load_config(ROOT/'configs/experiment_v6.json')
    assert b.reward.pop('invalid_lane_change') == -.05
    assert a == b
