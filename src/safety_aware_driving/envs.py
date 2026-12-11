from __future__ import annotations

from math import isfinite
from typing import Any, Literal, cast

import gymnasium as gym
import highway_env  # noqa: F401 - import registers HighwayEnv environments
import numpy as np

from .config import ExperimentConfig
from .risk import RiskSnapshot, assess_risk, lane_change_risk, boundary_lane_request
from .overtaking import UsefulLaneChange
from .risk import lane_is_unsafe
from .risk_response import response_cost, sustained_cost
from .maneuver import ManeuverMonitor, maneuver_state

Variant = Literal["baseline", "safety"]


class SafetyAwareRewardWrapper(gym.Wrapper):
    """Independent risk monitor with an optional multi-objective reward engine."""

    def __init__(
        self,
        env: gym.Env,
        *,
        variant: Variant,
        risk_config: dict[str, float],
        reward_config: dict[str, float],
    ) -> None:
        super().__init__(env)
        if variant not in ("baseline", "safety"):
            raise ValueError(f"Unknown variant: {variant}")
        self.variant = variant
        self.risk_config = risk_config
        self.reward_config = reward_config
        for name in ('braking_response_deficit', 'unsafe_corridor_exposure'):
            weight = reward_config.get(name, 0.0)
            if not isfinite(weight) or not -.15 <= weight <= 0:
                raise ValueError(f'{name} must be in [-0.15, 0]')
        response_weight = reward_config.get("unresolved_closing_risk", 0.0)
        if not isfinite(response_weight) or not -0.15 <= response_weight <= 0:
            raise ValueError("unresolved_closing_risk must be in [-0.15, 0]")
        sustained_weight = reward_config.get("sustained_following_risk", 0.0)
        if not isfinite(sustained_weight) or not -0.15 <= sustained_weight <= 0:
            raise ValueError("sustained_following_risk must be in [-0.15, 0]")
        if "sustained_following_risk" in reward_config and "unresolved_closing_risk" in reward_config:
            raise ValueError("Choose one risk-response term; do not stack V14 and V17")
        clear_factor = reward_config.get("clear_acceleration_comfort_factor", 1.0)
        if not isfinite(clear_factor) or not 0.0 <= clear_factor <= 1.0:
            raise ValueError("clear_acceleration_comfort_factor must be in [0, 1]")
        increment = reward_config.get("invalid_lane_change_increment", 0.0)
        cap = reward_config.get("invalid_lane_change_max_penalty", 0.2)
        if not isfinite(increment) or increment < 0:
            raise ValueError("invalid_lane_change_increment must be finite and nonnegative")
        if not isfinite(cap) or cap < 0:
            raise ValueError("invalid_lane_change_max_penalty must be finite and nonnegative")
        if increment:
            base = reward_config.get("invalid_lane_change", float("nan"))
            if not isfinite(base) or base > 0 or cap < abs(base):
                raise ValueError("invalid_lane_change escalation requires a nonpositive base and cap >= abs(base)")
        self._invalid_lane_streak = 0
        factor = reward_config.get("necessary_braking_comfort_factor", 1.0)
        if not isfinite(factor) or not 0.0 <= factor <= 1.0:
            raise ValueError("necessary_braking_comfort_factor must be in [0, 1]")
        strength = reward_config.get("risk_speed_discount", 0.0)
        if not isfinite(strength) or not 0.0 <= strength <= 1.0:
            raise ValueError("risk_speed_discount must be in [0, 1]")
        ramp = reward_config.get("low_speed_ramp", 0.0)
        if not isfinite(ramp) or not 0.0 <= ramp <= 1.0:
            raise ValueError("low_speed_ramp must be in [0, 1]")
        if ramp and (not isfinite(reward_config["target_speed_mps"]) or reward_config["target_speed_mps"] <= 0):
            raise ValueError("low_speed_ramp requires a positive finite target speed")
        self._previous_speed = 0.0
        self._previous_acceleration = 0.0
        self._previous_lane: Any = None
        self._near_miss_active = False
        self._elapsed_s = 0.0
        self._last_lane_request_s = float("-inf")
        self._reward_totals: dict[str, float] = {}
        self._useful_change = UsefulLaneChange()
        self._maneuver_monitor = ManeuverMonitor()

    def reset(self, **kwargs: Any):
        observation, info = self.env.reset(**kwargs)
        raw = cast(Any, self.env.unwrapped)
        self._previous_speed = float(raw.vehicle.speed)
        self._previous_acceleration = 0.0
        self._previous_lane = raw.vehicle.lane_index
        self._near_miss_active = False
        self._elapsed_s = 0.0
        self._last_lane_request_s = float("-inf")
        self._reward_totals = {}
        self._invalid_lane_streak = 0
        self._useful_change = UsefulLaneChange()
        snapshot = assess_risk(raw, self.risk_config)
        self._maneuver_monitor.reset(maneuver_state(raw))
        info.update(self._monitor_info(snapshot, 0.0, 0.0, False, False))
        return observation, info

    def step(self, action: Any):
        raw = cast(Any, self.env.unwrapped)
        pre_maneuver = maneuver_state(raw)
        requested, unsafe_request = lane_change_risk(raw, action, self.risk_config)
        invalid_request = boundary_lane_request(raw, action)
        # V11 excludes a still-unfinished manoeuvre from boundary punishment.
        # Keep the raw boundary flag for diagnostics and legacy reward semantics.
        penalized_invalid = invalid_request
        if self.reward_config.get("invalid_lane_change_increment", 0.0):
            ego = raw.vehicle
            target_lane = raw.road.network.get_lane(ego.target_lane_index)
            lateral = target_lane.local_coordinates(ego.position)[1]
            settled = ego.lane_index == ego.target_lane_index and abs(lateral) <= 0.25
            penalized_invalid = invalid_request and settled
        self._invalid_lane_streak = self._invalid_lane_streak + 1 if penalized_invalid else 0
        repeated = requested and (
            self._elapsed_s - self._last_lane_request_s
            < self.risk_config.get("lane_change_cooldown_s", 3.0)
        )
        if requested:
            self._last_lane_request_s = self._elapsed_s
        pre_risk = assess_risk(raw, self.risk_config)
        joint_feedback = any(name in self.reward_config for name in
                             ('braking_response_deficit', 'unsafe_corridor_exposure'))
        if joint_feedback:
            from .joint_response import lateral_corridor
            pre_corridor = lateral_corridor(raw, self.risk_config, action)
            tracked_front, _ = raw.road.neighbour_vehicles(raw.vehicle, raw.vehicle.lane_index)
        pre_centered = self._centered_in_target_lane(raw)
        pre_position = raw.vehicle.position.copy()
        pre_lane = raw.vehicle.lane_index
        if self.reward_config.get("useful_lane_change", 0.0) > 0:
            self._useful_change.before_step(raw, action, self._elapsed_s, self.risk_config, self.reward_config)
        observation, base_reward, terminated, truncated, info = self.env.step(action)
        raw = cast(Any, self.env.unwrapped)
        dt = 1.0 / float(raw.config["policy_frequency"])
        info.update(self._maneuver_monitor.step(
            pre_maneuver, maneuver_state(raw), dt, bool(raw.vehicle.crashed)))
        speed = float(raw.vehicle.speed)
        acceleration = (speed - self._previous_speed) / dt
        jerk = (acceleration - self._previous_acceleration) / dt
        current_lane = raw.vehicle.lane_index
        lane_change = current_lane != self._previous_lane
        snapshot = assess_risk(raw, self.risk_config)
        near_miss_event = snapshot.near_miss and not self._near_miss_active

        components = self._reward_components(snapshot, acceleration, jerk, lane_change)
        if joint_feedback:
            from .joint_response import (braking_deficit_cost, corridor_exposure_cost,
                                         lateral_corridor, lateral_escape_in_time,
                                         safe_lateral_escape)
            post_corridor = lateral_corridor(raw, self.risk_config)
            corridor_safe_escape = safe_lateral_escape(pre_corridor, post_corridor)
            safe_escape = corridor_safe_escape
            relative_deceleration = 0.
            if tracked_front is not None:
                # Exempt braking only if leaving the tracked vehicle's lane in time.
                source = raw.road.network.get_lane(pre_lane)
                safe_escape = corridor_safe_escape and lateral_escape_in_time(
                    abs(source.local_coordinates(pre_position)[1]),
                    abs(source.local_coordinates(raw.vehicle.position)[1]),
                    pre_risk, dt, .5 * (float(raw.vehicle.WIDTH) + float(tracked_front.WIDTH)))
                closing_after = max(0., speed - float(tracked_front.speed))
                relative_deceleration = (pre_risk.closing_speed_mps - closing_after) / dt
            if 'braking_response_deficit' in self.reward_config:
                cost, required = braking_deficit_cost(
                    pre_risk, relative_deceleration, safe_escape, bool(raw.vehicle.crashed),
                    self.reward_config['braking_response_deficit'], dt, self.risk_config['min_gap_m'])
                components['braking_response_deficit'] = cost
                info['safety/required_relative_deceleration_mps2'] = required
                info['safety/actual_relative_deceleration_mps2'] = relative_deceleration
            if 'unsafe_corridor_exposure' in self.reward_config:
                components['unsafe_corridor_exposure'] = corridor_exposure_cost(
                    pre_corridor, post_corridor, self.reward_config['unsafe_corridor_exposure'], dt)
            info['safety/pre_corridor_unsafe'] = pre_corridor['unsafe']
            info['safety/post_corridor_unsafe'] = post_corridor['unsafe']
            info['safety/corridor_safe_lateral_escape'] = corridor_safe_escape
            info['safety/safe_lateral_escape'] = safe_escape
        if "sustained_following_risk" in self.reward_config:
            components["sustained_following_risk"] = sustained_cost(
                snapshot, self.reward_config["sustained_following_risk"], dt,
            )
        if "unresolved_closing_risk" in self.reward_config:
            target = raw.vehicle.target_lane_index
            lane = raw.road.network.get_lane(target)
            lateral_before = abs(lane.local_coordinates(pre_position)[1])
            lateral_after = abs(lane.local_coordinates(raw.vehicle.position)[1])
            safe_progress = bool(
                target != pre_lane and lateral_before - lateral_after > 0.01
                and not unsafe_request
                and not lane_is_unsafe(raw, target, self.risk_config)
            )
            components["unresolved_closing_risk"] = response_cost(
                pre_risk, snapshot, acceleration, safe_progress,
                bool(raw.vehicle.crashed), self.reward_config["unresolved_closing_risk"], dt,
            )
            info["safety/safe_lateral_risk_response"] = safe_progress
        braking_relief = self._braking_comfort_factor(
            pre_risk, raw.action_type.actions[int(action)], acceleration,
            bool(raw.vehicle.crashed),
        )
        components["acceleration"] *= braking_relief
        components["jerk"] *= braking_relief
        acceleration_relief = self._clear_acceleration_factor(
            pre_risk, snapshot, raw.action_type.actions[int(action)],
            acceleration, pre_centered,
        )
        components["acceleration"] *= acceleration_relief
        components["jerk"] *= acceleration_relief
        if "invalid_lane_change" in self.reward_config:
            penalty = self.reward_config["invalid_lane_change"]
            increment = self.reward_config.get("invalid_lane_change_increment", 0.0)
            if increment and penalized_invalid:
                penalty = -min(
                    abs(penalty) + increment * (self._invalid_lane_streak - 1),
                    self.reward_config.get("invalid_lane_change_max_penalty", 0.2),
                )
            components["invalid_lane_change"] = penalty * float(penalized_invalid)
        useful_change = False
        if self.reward_config.get("useful_lane_change", 0.0) > 0:
            useful_change = self._useful_change.after_step(
                raw, self._elapsed_s + dt, self.risk_config, self.reward_config
            )
            components["useful_lane_change"] = self.reward_config["useful_lane_change"] * float(useful_change)
        # Optional v3 terms: older configurations preserve their original rewards.
        if "unsafe_lane_change" in self.reward_config:
            components["lane_change"] = self.reward_config["lane_change"] * float(requested)
            components["unsafe_lane_change"] = self.reward_config["unsafe_lane_change"] * float(unsafe_request)
            components["repeated_lane_change"] = self.reward_config.get("repeated_lane_change", 0.0) * float(repeated)
        reward = float(base_reward)
        if self.variant == "safety":
            reward = float(sum(components.values()))

        info.update(
            self._monitor_info(
                snapshot, acceleration, jerk, lane_change, near_miss_event
            )
        )
        info["safety/base_reward"] = float(base_reward)
        info["safety/reward_components"] = components
        info["safety/shaped_reward"] = reward
        info["safety/useful_lane_change_event"] = useful_change
        self._elapsed_s += dt
        info["safety/elapsed_s"] = self._elapsed_s
        info["safety/lane_change_requested"] = requested
        info["safety/invalid_lane_change_request"] = invalid_request
        info["safety/invalid_lane_change_penalized"] = penalized_invalid
        info["safety/invalid_lane_change_streak"] = self._invalid_lane_streak
        info["safety/unsafe_lane_change_request"] = unsafe_request
        info["safety/repeated_lane_change_request"] = repeated
        info["safety/pre_step_ttc_s"] = pre_risk.ttc_s
        info["safety/pre_step_thw_s"] = pre_risk.thw_s
        info["safety/braking_comfort_factor"] = braking_relief
        info["safety/clear_acceleration_comfort_factor"] = acceleration_relief
        info["safety/speed_reward_factor"] = self._speed_reward_factor(snapshot)
        for name, value in components.items():
            self._reward_totals[name] = self._reward_totals.get(name, 0.0) + value
        if terminated or truncated:
            info["safety/episode_reward_components"] = dict(self._reward_totals)

        self._previous_speed = speed
        self._previous_acceleration = acceleration
        self._previous_lane = current_lane
        self._near_miss_active = snapshot.near_miss
        return observation, reward, terminated, truncated, info

    @staticmethod
    def _centered_in_target_lane(raw: Any) -> bool:
        ego = raw.vehicle
        lane = raw.road.network.get_lane(ego.target_lane_index)
        return bool(ego.lane_index == ego.target_lane_index
                    and abs(lane.local_coordinates(ego.position)[1]) <= 0.25)

    def _clear_acceleration_factor(
        self, before: RiskSnapshot, after: RiskSnapshot, action_label: str,
        acceleration: float, pre_centered: bool,
    ) -> float:
        """V12 low-risk progress experiment, not a safety shield or bonus.

        Retain full costs for braking, lane manoeuvres, unsafe following and
        acceleration above the speed objective. IDLE may continue accelerating
        toward an already selected target, so assess actual acceleration too.
        """
        factor = self.reward_config.get("clear_acceleration_comfort_factor", 1.0)
        if factor == 1.0:
            return 1.0
        raw = cast(Any, self.env.unwrapped)
        ego = raw.vehicle
        target = self.reward_config["target_speed_mps"]
        if (action_label not in ("FASTER", "IDLE") or acceleration <= 1e-6
                or ego.crashed or not pre_centered or not self._centered_in_target_lane(raw)
                or self._previous_speed >= target or ego.speed > target
                or ego.target_speed > target):
            return 1.0
        # Conservative margins, checked on both sides of the transition.
        for risk in (before, after):
            if (risk.near_miss or risk.unsafe_headway
                    or not (risk.gap_m >= 60.0 and risk.ttc_s >= 6.0 and risk.thw_s >= 3.0)):
                return 1.0
        return factor

    def _braking_comfort_factor(
        self, pre_risk: RiskSnapshot, action_label: str,
        acceleration: float, crashed: bool,
    ) -> float:
        # Pre-action risk avoids rewarding a manoeuvre for creating its own danger.
        # A lower cost is not a positive braking bonus or an action override.
        if (action_label == "SLOWER" and acceleration < -1e-6 and not crashed
                and pre_risk.closing_speed_mps > 0.0
                and (pre_risk.near_miss or pre_risk.unsafe_headway)):
            return self.reward_config.get("necessary_braking_comfort_factor", 1.0)
        return 1.0

    def _speed_reward_factor(self, risk: RiskSnapshot) -> float:
        """Post-step longitudinal risk scales speed reward, never the action.

        Missing front vehicle yields infinite TTC/THW and no discount. Short
        headway still counts when closing speed is zero. Legacy default is off.
        """
        strength = self.reward_config.get("risk_speed_discount", 0.0)
        ttc_risk = max(0.0, min(1.0, 1.0 - risk.ttc_s / self.risk_config["near_miss_ttc_s"])) if isfinite(risk.ttc_s) else 0.0
        headway_risk = max(0.0, min(1.0, 1.0 - risk.thw_s / self.risk_config["safe_headway_s"])) if isfinite(risk.thw_s) else 0.0
        return 1.0 - strength * max(ttc_risk, headway_risk)

    def _reward_components(
        self,
        risk: RiskSnapshot,
        acceleration: float,
        jerk: float,
        lane_change: bool,
    ) -> dict[str, float]:
        w = self.reward_config
        raw = cast(Any, self.env.unwrapped)
        crashed = bool(raw.vehicle.crashed)
        if isfinite(risk.ttc_s):
            ttc_risk = np.clip(
                (self.risk_config["near_miss_ttc_s"] - risk.ttc_s)
                / self.risk_config["near_miss_ttc_s"],
                0.0,
                1.0,
            )
        else:
            ttc_risk = 0.0
        if isfinite(risk.thw_s):
            headway_risk = np.clip(
                (self.risk_config["safe_headway_s"] - risk.thw_s)
                / self.risk_config["safe_headway_s"],
                0.0,
                1.0,
            )
        else:
            headway_risk = 0.0
        speed_error = abs(float(raw.vehicle.speed) - w["target_speed_mps"])
        speed_score = np.clip(1.0 - speed_error / w["speed_tolerance_mps"], 0.0, 1.0)
        # V10 replaces the low-speed dead zone with a continuous progress score.
        # At/above the target retain the original curve; legacy default is off.
        if w.get("low_speed_ramp", 0.0) and float(raw.vehicle.speed) < w["target_speed_mps"]:
            progress = np.clip(float(raw.vehicle.speed) / w["target_speed_mps"], 0.0, 1.0)
            blend = w["low_speed_ramp"]
            speed_score = (1.0 - blend) * speed_score + blend * progress
        acceleration_cost = np.clip(abs(acceleration) / w["acceleration_scale"], 0.0, 1.0)
        # Legacy configs saturate at one. V7 extends the same linear curve
        # beyond 10 m/s^3 without changing the weight or low-jerk behaviour.
        jerk_cost = np.clip(abs(jerk) / w["jerk_scale"], 0.0, w.get("jerk_cost_cap", 1.0))
        return {
            "collision": w["collision"] * float(crashed),
            "near_miss": w["near_miss"] * float(ttc_risk),
            "unsafe_headway": w["unsafe_headway"] * float(headway_risk),
            "lane_change": w["lane_change"] * float(lane_change),
            "speed": w["speed"] * float(speed_score) * self._speed_reward_factor(risk),
            "acceleration": w["acceleration"] * float(acceleration_cost),
            "jerk": w["jerk"] * float(jerk_cost),
        }

    @staticmethod
    def _monitor_info(
        risk: RiskSnapshot,
        acceleration: float,
        jerk: float,
        lane_change: bool,
        near_miss_event: bool,
    ) -> dict[str, float | bool]:
        return {
            "safety/gap_m": risk.gap_m,
            "safety/ttc_s": risk.ttc_s,
            "safety/thw_s": risk.thw_s,
            "safety/near_miss": risk.near_miss,
            "safety/near_miss_event": near_miss_event,
            "safety/unsafe_headway": risk.unsafe_headway,
            "safety/lane_change_event": lane_change,
            "safety/acceleration_mps2": acceleration,
            "safety/jerk_mps3": jerk,
        }


def make_environment(
    config: ExperimentConfig,
    variant: Variant,
    *,
    render_mode: str | None = None,
) -> gym.Env:
    env_config = dict(config.environment)
    explicit_risk = env_config.pop("explicit_risk_features", False)
    if not isinstance(explicit_risk, bool):
        raise ValueError("explicit_risk_features must be boolean")
    adjacent_risk = env_config.pop("adjacent_risk_features", False)
    if not isinstance(adjacent_risk, bool):
        raise ValueError("adjacent_risk_features must be boolean")
    if adjacent_risk and not explicit_risk:
        raise ValueError("adjacent_risk_features requires explicit_risk_features")
    maneuver_features = env_config.pop("maneuver_features", False)
    if not isinstance(maneuver_features, bool):
        raise ValueError("maneuver_features must be boolean")
    if maneuver_features and not adjacent_risk:
        raise ValueError("maneuver_features requires adjacent_risk_features")
    longitudinal_features = env_config.pop("longitudinal_features", False)
    if not isinstance(longitudinal_features, bool):
        raise ValueError("longitudinal_features must be boolean")
    if longitudinal_features and not maneuver_features:
        raise ValueError("longitudinal_features requires maneuver_features")
    env_id = env_config.pop("id")
    env = gym.make(env_id, config=env_config, render_mode=render_mode)
    wrapped = SafetyAwareRewardWrapper(
        env,
        variant=variant,
        risk_config=dict(config.risk),
        reward_config=dict(config.reward),
    )
    if explicit_risk:
        from .risk_observation import ExplicitRiskObservation
        wrapped = ExplicitRiskObservation(wrapped, config.risk)
    if adjacent_risk:
        from .adjacent_observation import AdjacentRiskObservation
        wrapped = AdjacentRiskObservation(wrapped, config.risk)
    if maneuver_features:
        from .maneuver import ManeuverObservation
        wrapped = ManeuverObservation(wrapped)
    if longitudinal_features:
        from .longitudinal_observation import LongitudinalObservation
        wrapped = LongitudinalObservation(wrapped)
    return wrapped
