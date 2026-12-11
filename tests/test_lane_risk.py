from types import SimpleNamespace as NS

from safety_aware_driving.risk import lane_change_risk


def world(rear_speed=35.0, rear_x=-15.0):
    ego = NS(speed=20., position=[0., 0.], LENGTH=5., target_lane_index=("a", "b", 1))
    rear = NS(speed=rear_speed, position=[rear_x, 0.], LENGTH=5.)
    lane = NS(is_reachable_from=lambda p: True, local_coordinates=lambda p: p)
    network = NS(graph={"a": {"b": [lane] * 3}}, get_lane=lambda idx: lane)
    return NS(vehicle=ego, action_type=NS(actions={0: "LANE_LEFT", 1: "IDLE", 2: "LANE_RIGHT"}),
              road=NS(network=network, neighbour_vehicles=lambda ego, idx: (None, rear)))


THRESHOLDS = {"near_miss_ttc_s": 3., "safe_headway_s": 1.5, "min_gap_m": 5.}


def test_fast_rear_vehicle_makes_target_lane_unsafe():
    assert lane_change_risk(world(), 0, THRESHOLDS) == (True, True)


def test_distant_rear_vehicle_allows_safe_request():
    assert lane_change_risk(world(20., -100.), 0, THRESHOLDS) == (True, False)


def test_idle_and_boundary_are_not_lane_change_requests():
    env = world()
    assert lane_change_risk(env, 1, THRESHOLDS) == (False, False)
    env.vehicle.target_lane_index = ("a", "b", 0)
    assert lane_change_risk(env, 0, THRESHOLDS) == (False, False)
