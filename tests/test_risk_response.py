from dataclasses import replace
from pathlib import Path
import json
import pytest
from safety_aware_driving.risk import longitudinal_risk
from safety_aware_driving.risk_response import response_cost
from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment


RISK = longitudinal_risk(10, 25, 20)


@pytest.mark.parametrize('accel,progress,crash,expected', [
    (0, False, False, True), (1, False, False, True),
    (-1, False, False, False), (0, True, False, False),
    (0, True, True, True), (-1, False, True, True),
])
def test_actual_response(accel, progress, crash, expected):
    after = replace(RISK, closing_speed_mps=4.7)
    cost = response_cost(RISK, after, accel, progress, crash, -.15, .2)
    assert (cost < 0) == expected
    assert -.15 <= cost <= 0


def test_braking_without_reducing_closing_still_costs():
    assert response_cost(RISK, RISK, -1, False, False, -.15, .2) < 0


@pytest.mark.parametrize('risk', [longitudinal_risk(float('inf'), 25, 25),
    longitudinal_risk(100, 25, 20), longitudinal_risk(5, 20, 25),
    longitudinal_risk(5, 0, 0)])
def test_no_clear_road_or_stopped_penalty(risk):
    assert response_cost(risk, risk, 0, False, False, -.15, .2) == 0


def test_resolved_risk_and_time_scaling():
    clear = longitudinal_risk(100, 25, 25)
    assert response_cost(RISK, clear, 0, False, False, -.15, .2) == 0
    assert response_cost(RISK, RISK, 0, False, False, -.15, .1) == pytest.approx(
        response_cost(RISK, RISK, 0, False, False, -.15, .2) / 2)


def test_config_only_one_reward_change():
    root = Path(__file__).resolve().parents[1]
    old = json.loads((root/'configs/experiment_v12.json').read_text())
    new = json.loads((root/'configs/v14_risk_response/training_config.json').read_text())
    assert new['reward'].pop('unresolved_closing_risk') == -.15
    assert new == old


def test_wrapper_smoke_and_legacy_unchanged():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root/'configs/v14_risk_response/training_config.json')
    old = make_environment(config, 'safety')
    new = make_environment(config, 'safety')
    old.reward_config.pop('unresolved_closing_risk')
    try:
        old.reset(seed=411)
        new.reset(seed=411)
        for _ in range(3):
            _, a, _, _, ia = old.step(1)
            _, b, _, _, ib = new.step(1)
            cost = ib['safety/reward_components']['unresolved_closing_risk']
            assert b == pytest.approx(a + cost)
            assert 'unresolved_closing_risk' not in ia['safety/reward_components']
            assert cost <= 0
    finally:
        old.close()
        new.close()
