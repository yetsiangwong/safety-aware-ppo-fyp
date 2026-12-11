"""V14: bounded, outcome-based cost for unresolved closing risk (no shield)."""
from .risk import RiskSnapshot


def sustained_cost(after: RiskSnapshot, weight: float, dt: float) -> float:
    """V17 residual exposure cost, without an action/braking exemption.

    Headway also catches close following at equal speeds before TTC becomes
    small. Missing front and a stationary non-closing ego have infinite
    headway/TTC, hence zero cost. No positive bonus or action override.
    """
    residual = max(0.0, 1.0 - after.ttc_s / 5.0, 1.0 - after.thw_s / 1.5)
    return weight * min(residual, 1.0) * dt / 0.2


def severity(risk: RiskSnapshot) -> float:
    if risk.closing_speed_mps <= 0.5:
        return 0.0
    return max(0.0, 1.0 - risk.ttc_s / 5.0, 1.0 - risk.thw_s / 1.5)


def response_cost(before, after, acceleration, safe_lateral_progress, crashed, weight, dt):
    """No positive bonus; IDLE continuing real braking also counts as response.

    Small fixed tolerances reject numerical noise. No hidden duration counter.
    Safe lateral progress must be measured, not inferred from the action name.
    """
    risk = severity(before)
    if not risk or not severity(after):
        return 0.0
    braking = acceleration < -0.2 and before.closing_speed_mps - after.closing_speed_mps > 0.02
    if not crashed and (braking or safe_lateral_progress):
        return 0.0
    return weight * risk * dt / 0.2
