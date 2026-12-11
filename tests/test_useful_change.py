from types import SimpleNamespace as NS
from pathlib import Path
import pytest
from safety_aware_driving.overtaking import UsefulLaneChange
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment

RISK = dict(near_miss_ttc_s=3., safe_headway_s=1.5, min_gap_m=5.)
REWARD = dict(useful_lane_change=.3)


def world(rear=None, front_speed=15.):
    ego = NS(lane_index=('a','b',1), target_lane_index=('a','b',1),
             position=[0.,4.], speed=25., LENGTH=5., crashed=False)
    front = NS(position=[45.,4.], speed=front_speed, LENGTH=5.)
    lanes = [NS(local_coordinates=lambda p, i=i: (p[0],p[1]-4*i),
                is_reachable_from=lambda p: True) for i in range(3)]
    neighbours = {0: (None,rear), 1: (front,None), 2: (None,None)}
    road = NS(network=NS(graph={'a':{'b':lanes}},get_lane=lambda idx: lanes[idx[2]]),
              neighbour_vehicles=lambda v, idx: neighbours[idx[2]])
    return NS(vehicle=ego,road=road,action_type=NS(actions={0:'LANE_LEFT',1:'IDLE',2:'LANE_RIGHT'})), neighbours


def complete(env):
    env.vehicle.lane_index = env.vehicle.target_lane_index = ('a','b',0)
    env.vehicle.position[1] = 0.


def test_completed_safe_improvement_pays_once():
    env, _ = world()
    tracker = UsefulLaneChange()
    tracker.before_step(env,0,0,RISK,REWARD)
    env.vehicle.target_lane_index = ('a','b',0)
    assert not tracker.after_step(env,.2,RISK,REWARD)
    complete(env)
    assert tracker.after_step(env,1.,RISK,REWARD)
    assert not tracker.after_step(env,1.2,RISK,REWARD)
    env.vehicle.lane_index = env.vehicle.target_lane_index = ('a','b',1)
    env.vehicle.position[1] = 4.
    tracker.before_step(env,0,20.,RISK,REWARD)
    assert tracker.pending is None  # same obstacle cannot be farmed


def test_fast_rear_vehicle_blocks_bonus():
    env, _ = world(NS(position=[-10.,0.],speed=35.,LENGTH=5.))
    tracker = UsefulLaneChange()
    tracker.before_step(env,0,0,RISK,REWARD)
    assert tracker.pending is None


@pytest.mark.parametrize('reason',['crash','timeout','no_improvement','unsafe_completion'])
def test_failed_manoeuvre_never_pays(reason):
    env, neighbours = world()
    tracker = UsefulLaneChange()
    tracker.before_step(env,0,0,RISK,REWARD)
    complete(env)
    if reason == 'crash':
        env.vehicle.crashed = True
    if reason == 'no_improvement':
        neighbours[0] = (NS(position=[200.,0.],speed=15.,LENGTH=5.),None)
    if reason == 'unsafe_completion':
        neighbours[0] = (None,NS(position=[-6.,0.],speed=35.,LENGTH=5.))
    assert not tracker.after_step(env,6. if reason == 'timeout' else 1.,RISK,REWARD)


def test_no_slow_front_no_bonus():
    env, _ = world(front_speed=26.)
    tracker = UsefulLaneChange()
    tracker.before_step(env,0,0,RISK,REWARD)
    assert tracker.pending is None


def test_v4_and_v5_baseline_rewards_unchanged():
    root = Path(__file__).resolve().parents[1]
    a = make_environment(load_config(root/'configs/experiment_v4.json'),'baseline')
    b = make_environment(load_config(root/'configs/experiment_v5.json'),'baseline')
    try:
        a.reset(seed=200)
        b.reset(seed=200)
        for action in [0,1,4,1,2,1]:
            ar, br = a.step(action), b.step(action)
            assert ar[1:4] == br[1:4]
    finally:
        a.close()
        b.close()
