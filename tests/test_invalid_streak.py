from pathlib import Path

import pytest

from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment

ROOT = Path(__file__).resolve().parents[1]


def build(version=11, variant="safety"):
    config = load_config(ROOT / f"configs/experiment_v{version}.json")
    config.environment["vehicles_count"] = 0
    env = make_environment(config, variant)
    env.reset(seed=22)
    place(env)
    return env


def place(env, index=0, lateral=0.0, current=None):
    ego = env.unwrapped.vehicle
    target = ("0", "1", index)
    lane = env.unwrapped.road.network.get_lane(target)
    ego.position = lane.position(100.0, lateral)
    ego.target_lane_index = target
    ego.lane_index = target if current is None else ("0", "1", current)
    ego.lane = env.unwrapped.road.network.get_lane(ego.lane_index)
    ego.heading = 0.0
    env._previous_lane = ego.lane_index


@pytest.mark.parametrize("lane,action", [(0, 0), (3, 2)])
def test_escalation_without_danger_and_reset(lane, action):
    env = build()
    try:
        place(env, lane)
        for count, expected in enumerate([-.05, -.10, -.15, -.20, -.20, -.20], 1):
            info = env.step(action)[4]
            assert not info["safety/near_miss"]
            assert info["safety/invalid_lane_change_streak"] == count
            assert info["safety/reward_components"]["invalid_lane_change"] == pytest.approx(expected)
        info = env.step(1)[4]
        assert info["safety/invalid_lane_change_streak"] == 0
        assert info["safety/reward_components"]["invalid_lane_change"] == 0
        assert env.step(action)[4]["safety/reward_components"]["invalid_lane_change"] == -.05
        env.reset(seed=22)
        place(env, lane)
        assert env.step(action)[4]["safety/invalid_lane_change_streak"] == 1
    finally:
        env.close()


@pytest.mark.parametrize("action", [1, 2, 3, 4])
def test_other_actions_reset_without_invalid_penalty(action):
    env = build()
    try:
        env.step(0)
        env.step(0)
        info = env.step(action)[4]
        assert info["safety/invalid_lane_change_streak"] == 0
        assert info["safety/reward_components"]["invalid_lane_change"] == 0
    finally:
        env.close()


@pytest.mark.parametrize("current,lateral", [(1, 3.0), (0, 0.8)])
def test_unfinished_lane_change_is_exempt(current, lateral):
    env = build()
    try:
        env.step(0)
        env.step(0)
        place(env, 0, lateral, current)
        info = env.step(0)[4]
        assert info["safety/invalid_lane_change_request"]
        assert not info["safety/invalid_lane_change_penalized"]
        assert info["safety/invalid_lane_change_streak"] == 0
        assert info["safety/reward_components"]["invalid_lane_change"] == 0
    finally:
        env.close()


@pytest.mark.parametrize("variant", ["baseline", "safety"])
def test_v10_compatibility_no_action_override(variant):
    old, new = build(10, variant), build(11, variant)
    try:
        for action in [0]*6 + [1, 4, 3, 2, 1, 1]:
            a, b = old.step(action), new.step(action)
            assert (a[0] == b[0]).all()
            assert a[2:4] == b[2:4]
            ac, bc = (dict(x[4]["safety/reward_components"]) for x in (a, b))
            original = ac.pop("invalid_lane_change")
            updated = bc.pop("invalid_lane_change")
            assert original == (-.05 if a[4]["safety/invalid_lane_change_request"] else 0)
            assert ac == bc
            assert b[1] - a[1] == pytest.approx(updated-original if variant == "safety" else 0)
    finally:
        old.close()
        new.close()


def test_only_boundary_penalty_config_changes():
    old = load_config(ROOT / "configs/experiment_v10.json")
    new = load_config(ROOT / "configs/experiment_v11.json")
    assert new.reward.pop("invalid_lane_change_increment") == .05
    assert new.reward.pop("invalid_lane_change_max_penalty") == .2
    assert new == old


@pytest.mark.parametrize("key,value", [
    ("invalid_lane_change_increment", -.1),
    ("invalid_lane_change_increment", float("nan")),
    ("invalid_lane_change_max_penalty", .01),
    ("invalid_lane_change_max_penalty", float("inf")),
    ("invalid_lane_change", .05),
])
def test_reject_invalid_config(key, value):
    config = load_config(ROOT / "configs/experiment_v11.json")
    config.reward[key] = value
    with pytest.raises(ValueError, match="invalid_lane_change"):
        make_environment(config, "safety")
