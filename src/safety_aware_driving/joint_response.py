"""V20 bounded reward feedback, not a controller or action safety shield."""
from math import isfinite

from .maneuver import maneuver_state
from .risk import lane_is_unsafe
from .risk_response import severity


def braking_deficit_cost(before, relative_deceleration, safe_escape, crashed,
                         weight, dt, min_gap):
    """Penalize insufficient reduction of closing speed in a risky approach.

    The constant-relative-deceleration proxy c²/(2*(gap-buffer)) is bounded
    to [0.5,5] m/s². It is feedback, not a guaranteed stopping-distance model.
    IDLE continuing sufficient braking is treated like any other action.
    """
    risk = severity(before)
    if not risk or not isfinite(before.gap_m):
        return 0., 0.
    available = max(before.gap_m - min_gap, .5)
    required = min(5., max(.5, before.closing_speed_mps ** 2 / (2 * available)))
    if safe_escape and not crashed:
        return 0., required
    deficit = 1. if crashed else min(1., max(0., 1. - relative_deceleration / required))
    return weight * risk * deficit * dt / .2, required


def lateral_corridor(raw, thresholds, action=None):
    """Assess destination and intermediate lanes from actual lane to target.

    A new request uses the same target-relative bounds/reachability as the
    controller. While crossing, IDLE/SLOWER still retain the existing target.
    Source lane is excluded when leaving it; once inside the destination but
    not yet settled, destination risk still counts. Highway lane-index proxy,
    not a geometric swept-volume collision predictor or route-planning tool.
    """
    ego = raw.vehicle
    target = ego.target_lane_index
    if action is not None:
        label = raw.action_type.actions[int(action)]
        if label in ('LANE_LEFT', 'LANE_RIGHT'):
            start, end, index = target
            candidate = index + (-1 if label == 'LANE_LEFT' else 1)
            if 0 <= candidate < len(raw.road.network.graph[start][end]):
                proposed = (start,end,candidate)
                if raw.road.network.get_lane(proposed).is_reachable_from(ego.position):
                    target = proposed
    current = ego.lane_index
    if current[:2] != target[:2]:
        raise ValueError('V20 corridor feedback requires lanes on the same road segment')
    moving = target != current or not maneuver_state(raw)['settled']
    if target != ego.target_lane_index:
        lane = raw.road.network.get_lane(target)
        moving = current != target or abs(lane.local_coordinates(ego.position)[1]) > .4
    if not moving:
        indices = []
    elif current[2] == target[2]:
        indices = [target[2]]
    else:
        direction = 1 if target[2] > current[2] else -1
        indices = list(range(current[2]+direction, target[2]+direction, direction))
    unsafe = [int(i) for i in indices
              if lane_is_unsafe(raw, (target[0],target[1],i), thresholds)]
    lane = raw.road.network.get_lane(target)
    return dict(target=target, lanes=[int(i) for i in indices], unsafe=bool(unsafe),
                unsafe_lanes=unsafe, active=bool(moving),
                target_offset=abs(float(lane.local_coordinates(ego.position)[1])))


def corridor_exposure_cost(before, after, weight, dt):
    # New unsafe request is charged immediately, and exposure persists even
    # without another lateral request. At most one bounded charge per step.
    return weight * float(before['unsafe'] or after['unsafe']) * dt / .2


def safe_lateral_escape(before, after):
    return bool(before['active'] and before['target'] == after['target']
                and not before['unsafe'] and not after['unsafe']
                and before['target_offset'] - after['target_offset'] > .01)


def lateral_escape_in_time(offset_before, offset_after, risk, dt, clearance):
    """Whether lateral motion clears the conflicting front vehicle before TTC.

    Offsets are absolute distances from the centre of the lane holding that
    vehicle; clearance is half the summed widths. Moving toward that centre
    (e.g. already inside the destination lane) never counts as escape.
    Constant lateral rate and closing speed: a proxy, not a swept-volume check.
    """
    if offset_after >= clearance:
        return True
    rate = (offset_after - offset_before) / dt
    if rate <= .05:
        return False
    return (clearance - offset_after) / rate <= max(0., risk.ttc_s - dt)
