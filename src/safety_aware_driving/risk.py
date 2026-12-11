from __future__ import annotations

from dataclasses import dataclass
from math import inf, isfinite
from typing import Any


@dataclass(frozen=True)
class RiskSnapshot:
    gap_m: float
    ttc_s: float
    thw_s: float
    closing_speed_mps: float
    near_miss: bool
    unsafe_headway: bool


def longitudinal_risk(
    gap_m: float,
    ego_speed_mps: float,
    front_speed_mps: float,
    *,
    near_miss_ttc_s: float = 3.0,
    safe_headway_s: float = 1.5,
    min_gap_m: float = 5.0,
) -> RiskSnapshot:
    """Calculate TTC and THW for a front vehicle in the ego lane."""
    gap = max(gap_m, 0.0)
    ego_speed = max(ego_speed_mps, 0.0)
    front_speed = max(front_speed_mps, 0.0)
    closing_speed = max(ego_speed - front_speed, 0.0)
    ttc = gap / closing_speed if closing_speed > 1e-9 else inf
    thw = gap / ego_speed if ego_speed > 1e-9 else inf
    near_miss = gap <= min_gap_m or (isfinite(ttc) and ttc < near_miss_ttc_s)
    unsafe_headway = isfinite(thw) and thw < safe_headway_s
    return RiskSnapshot(gap, ttc, thw, closing_speed, near_miss, unsafe_headway)


def assess_risk(unwrapped_env: Any, thresholds: dict[str, float]) -> RiskSnapshot:
    """Read HighwayEnv's road state and assess the closest front vehicle."""
    ego = unwrapped_env.vehicle
    front, _ = unwrapped_env.road.neighbour_vehicles(ego, ego.lane_index)
    if front is None:
        return longitudinal_risk(
            inf,
            ego.speed,
            ego.speed,
            near_miss_ttc_s=thresholds["near_miss_ttc_s"],
            safe_headway_s=thresholds["safe_headway_s"],
            min_gap_m=thresholds["min_gap_m"],
        )
    lane = unwrapped_env.road.network.get_lane(ego.lane_index)
    ego_s = lane.local_coordinates(ego.position)[0]
    front_s = lane.local_coordinates(front.position)[0]
    vehicle_lengths = 0.5 * (float(ego.LENGTH) + float(front.LENGTH))
    gap = max(float(front_s - ego_s - vehicle_lengths), 0.0)
    return longitudinal_risk(
        gap,
        ego.speed,
        front.speed,
        near_miss_ttc_s=thresholds["near_miss_ttc_s"],
        safe_headway_s=thresholds["safe_headway_s"],
        min_gap_m=thresholds["min_gap_m"],
    )


def boundary_lane_request(env: Any, action: Any) -> bool:
    """Whether a request goes beyond the target lane's road boundary.

    Use target_lane_index, as HighwayEnv's controller does, including while
    a manoeuvre is in progress. Other unavailable/unsafe actions are separate.
    """
    label = env.action_type.actions[int(action)]
    if label not in ("LANE_LEFT", "LANE_RIGHT"):
        return False
    start, end, index = env.vehicle.target_lane_index
    candidate = index + (-1 if label == "LANE_LEFT" else 1)
    return not 0 <= candidate < len(env.road.network.graph[start][end])


def lane_change_risk(env: Any, action: Any, thresholds: dict[str, float]) -> tuple[bool, bool]:
    """Assess an executable lane-change request BEFORE stepping, including the rear car.

    This is a risk proxy, not a collision-cause classifier or an action shield.
    """
    label = env.action_type.actions[int(action)]
    if label not in ("LANE_LEFT", "LANE_RIGHT"):
        return False, False
    ego = env.vehicle
    start, end, index = ego.target_lane_index
    candidate = index + (-1 if label == "LANE_LEFT" else 1)
    if not 0 <= candidate < len(env.road.network.graph[start][end]):
        return False, False
    target = (start, end, candidate)
    lane = env.road.network.get_lane(target)
    if not lane.is_reachable_from(ego.position):
        return False, False
    return True, lane_is_unsafe(env, target, thresholds)


def lane_is_unsafe(env: Any, target: Any, thresholds: dict[str, float]) -> bool:
    """Front and rear gap/TTC/headway check for an explicit lane."""
    ego = env.vehicle
    lane = env.road.network.get_lane(target)
    front, rear = env.road.neighbour_vehicles(ego, target)
    ego_s = lane.local_coordinates(ego.position)[0]
    unsafe = False
    for other, ahead in ((front, True), (rear, False)):
        if other is None:
            continue
        other_s = lane.local_coordinates(other.position)[0]
        distance = other_s - ego_s if ahead else ego_s - other_s
        gap = distance - 0.5 * (float(ego.LENGTH) + float(other.LENGTH))
        follower, leader = (ego, other) if ahead else (other, ego)
        risk = longitudinal_risk(
            gap, follower.speed, leader.speed,
            near_miss_ttc_s=thresholds["near_miss_ttc_s"],
            safe_headway_s=thresholds["safe_headway_s"],
            min_gap_m=thresholds["min_gap_m"],
        )
        unsafe = unsafe or risk.near_miss or risk.unsafe_headway
    return unsafe
