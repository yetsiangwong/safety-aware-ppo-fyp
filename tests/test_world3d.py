import math

import numpy as np
import pytest

from safety_aware_driving.world3d.routes import ROUTES
from safety_aware_driving.world3d.server import _options
from safety_aware_driving.world3d.sim import FASTER, IDLE, LEFT, SLOWER, Showcase, light_states


def test_highway_follows_expressway_design_limits():
    highway = ROUTES['highway']()
    assert not highway.loop and highway.length >= 10000  # Covers HighwayEnv's 10 km road.
    assert np.max(np.abs(np.gradient(highway.z))) <= .045 + 1e-6  # Grades at most 4.5%.
    assert 1/np.max(np.abs(highway.curvature)) >= 899  # Bends of at least 900 m radius.
    assert np.max(np.abs(np.diff(highway.curvature))) < 1e-5  # Clothoids: no curvature jumps.
    assert np.max(np.abs(highway.bank)) <= .06 + 1e-9
    bend = int(np.argmax(highway.curvature))  # A left-hand bend lowers the left (+d) side.
    *_, z_right, _, _, roll = highway.pose(bend, 0)
    assert highway.pose(bend, 12)[2] < z_right and roll > 0
    city = ROUTES['city']()
    stops = [j.stop_s for j in city.junctions]
    assert stops == sorted(stops) and {j.turn for j in city.junctions} == {-1, 0, 1}


def test_lane_index_grows_to_the_left_for_left_hand_traffic():
    route = ROUTES['highway']()
    x0, y0, *_ = route.pose(0, 0)
    x1, y1, *_ = route.pose(0, 4)
    assert (x1 - x0, y1 - y0) == pytest.approx((0, 4))  # Heading +x, lane 1 is to the left (+y).


def test_signal_cycle_has_all_red_between_directions():
    for t in np.arange(0, 38, .25):
        ours, cross = light_states(0, t)
        assert not (ours != 'R' and cross != 'R')


def test_full_visibility_gives_the_trained_observation():
    showcase = Showcase('highway', 'clear', scene_seed=7000)
    try:
        observation, _ = showcase.env.reset(seed=7000)
        assert np.allclose(observation, showcase.policy_observation(showcase._others()))
    finally:
        showcase.close()


def test_haze_hides_far_vehicles_from_the_model_only():
    showcase = Showcase('highway', 'haze', scene_seed=7000)
    try:
        ego_s = showcase._s(showcase.ego)
        visible = showcase.visible()
        assert visible and all(abs(showcase._s(v) - ego_s) <= 60 for v in visible)
        assert len(showcase._others()) > len(visible)
        showcase.step()
        assert 'safety/ttc_s' in showcase.info  # The monitor still reports from the true state.
    finally:
        showcase.close()


def test_city_rule_layer_stops_for_red_light():
    showcase = Showcase('city', 'clear', scene_seed=7001)
    try:
        junction = showcase.route.junctions[0]
        showcase.t = next(t for t in np.arange(0, 38, .5) if light_states(junction.light, t)[0] == 'R')
        ego = showcase.ego
        ego.position[0] = junction.stop_s - ego.LENGTH/2 - 12
        ego.speed = 10.
        action, reason = showcase._rule(IDLE)
        assert action == SLOWER and reason.startswith('Red light')
    finally:
        showcase.close()


def test_server_lists_scenes_weather_and_events():
    options = _options()
    assert set(options['scenes']) == {'highway', 'city'}
    assert set(options['weather']) == {'clear', 'monsoon', 'haze', 'night_rain'}
    assert options['durations']['highway'] == 300 and 'normal' in options['events']
    assert math.isfinite(options['scene_seeds']['city'])


def test_signal_braking_stays_real_for_rolling_back_cars():
    showcase = Showcase('city', 'clear', scene_seed=7001)
    try:
        junction = showcase.route.junctions[0]
        showcase.t = next(t for t in np.arange(0, 38, .5) if light_states(junction.light, t)[0] == 'R')
        car = min(showcase._others(), key=lambda v: abs(showcase._s(v) - junction.stop_s))
        car.position[0] = junction.stop_s - car.LENGTH/2 - 3
        car.speed = -.1
        assert isinstance(showcase._signal_acceleration(car), float)
    finally:
        showcase.close()


def test_waiting_cars_never_roll_backwards():
    showcase = Showcase('city', 'clear', scene_seed=7001)
    try:
        for _ in range(250):  # Includes queues at the first red lights.
            showcase.step()
            assert all(v.speed > -1e-6 for v in showcase.raw.road.vehicles if not v.crashed)
    finally:
        showcase.close()


def test_guard_keeps_a_gap_in_queues_but_allows_lane_changes():
    showcase = Showcase('highway', 'clear', scene_seed=7000, guard=True)
    try:
        ego = showcase.ego
        ahead = [v for v in showcase._others() if v.lane_index == ego.lane_index and showcase._s(v) > showcase._s(ego)]
        front = min(ahead, key=showcase._s)
        front.speed, ego.speed = 0., 0.5
        front.position[0] = showcase._s(ego) + (front.LENGTH + ego.LENGTH)/2 + 6  # 6 m gap, crawling.
        showcase._visible = [front]
        assert showcase._rule(FASTER) == (IDLE, 'Safety guard: keep 8 m')
        assert showcase._rule(LEFT) == (LEFT, '')
    finally:
        showcase.close()
