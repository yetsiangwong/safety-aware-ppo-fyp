from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExperimentConfig:
    environment: dict[str, Any]
    risk: dict[str, float]
    reward: dict[str, float]
    ppo: dict[str, Any]


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and minimally validate the reproducible experiment configuration."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    required = {"environment", "risk", "reward", "ppo"}
    missing = required.difference(raw)
    if missing:
        raise ValueError(f"Configuration is missing sections: {sorted(missing)}")
    if "id" not in raw["environment"]:
        raise ValueError("environment.id is required")
    return ExperimentConfig(**{name: raw[name] for name in required})

