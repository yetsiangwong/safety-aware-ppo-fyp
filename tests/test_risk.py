from math import isinf

from safety_aware_driving.risk import longitudinal_risk


def test_ttc_and_thw_for_closing_vehicle() -> None:
    risk = longitudinal_risk(20.0, 25.0, 15.0)
    assert risk.ttc_s == 2.0
    assert risk.thw_s == 0.8
    assert risk.near_miss
    assert risk.unsafe_headway


def test_no_front_risk_when_not_closing() -> None:
    risk = longitudinal_risk(30.0, 20.0, 25.0)
    assert isinf(risk.ttc_s)
    assert risk.thw_s == 1.5
    assert not risk.near_miss
    assert not risk.unsafe_headway


def test_small_gap_is_near_miss_even_without_closing() -> None:
    risk = longitudinal_risk(4.5, 10.0, 10.0)
    assert risk.near_miss

