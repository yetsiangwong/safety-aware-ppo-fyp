from pathlib import Path

from safety_aware_driving.config import load_config


def test_experiment_config_loads() -> None:
    config = load_config(Path("configs/experiment.json"))
    assert config.environment["vehicles_count"] == 60
    assert config.risk["near_miss_ttc_s"] == 3.0
    assert config.ppo["clip_range"] == 0.2

