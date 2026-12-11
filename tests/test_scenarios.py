from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.scenarios import CASES, ScenarioWrapper

CONFIG = 'configs/v21_stable_ppo/training_config.json'


def run(case, scene=200, steps=60):
    env = ScenarioWrapper(make_environment(load_config(CONFIG), 'safety'), case)
    env.reset(seed=scene)
    infos = []
    for _ in range(steps):
        *_, terminated, truncated, info = env.step(4)  # SLOWER: ego stays well back.
        infos.append(info)
        if terminated or truncated:
            break
    return env, infos


def test_normal_case_changes_nothing():
    plain = make_environment(load_config(CONFIG), 'safety')
    plain.reset(seed=200)
    wrapped, infos = run('normal', steps=20)
    for _ in range(20):
        plain.step(4)
    assert [v.position.tolist() for v in plain.unwrapped.road.vehicles] == \
        [v.position.tolist() for v in wrapped.unwrapped.road.vehicles]
    assert not infos[-1]['scenario/triggered']


def test_stopped_vehicle_placed_ahead_and_stays_stopped():
    env, infos = run('stopped_vehicle', steps=1)
    stopped = env.event_vehicles[0]
    assert infos[0]['scenario/trigger_step'] == 0
    assert stopped.lane_index == env.unwrapped.vehicle.lane_index and 170 < env._offset(stopped) <= 180
    for _ in range(30):
        env.step(4)
    assert stopped.speed < .1


def test_accident_blocks_two_lanes_and_wrecks_stay_put():
    env, infos = run('accident', steps=1)
    wrecks = env.event_vehicles
    ego_lane = env.unwrapped.vehicle.lane_index[2]
    assert len(wrecks) == 2 and all(w.crashed for w in wrecks)
    assert ego_lane in {w.lane_index[2] for w in wrecks}
    assert len({w.lane_index[2] for w in wrecks}) == 2
    assert all(200 < env._offset(w) < 230 for w in wrecks)
    start = [w.position.copy() for w in wrecks]
    for _ in range(30):
        env.step(4)
    assert all((w.position == p).all() and w.speed == 0 for w, p in zip(wrecks, start))


def test_traffic_slowdown_fires_at_eight_seconds_and_recovers():
    env, infos = run('traffic_slowdown', steps=130)
    assert infos[40]['scenario/trigger_step'] == 40 and infos[40]['scenario/event_active']
    assert env.phase == 'done' and env.event_vehicles
    assert all(v.color is None for v in env.event_vehicles)


def test_every_case_has_presentation_metadata():
    assert CASES['normal'].duration_s == 300
    assert all(case.duration_s == 60 for name, case in CASES.items() if name != 'normal')
