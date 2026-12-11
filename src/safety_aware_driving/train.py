from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .config import load_config
from .envs import Variant, make_environment


class RewardDiagnosticsCallback(BaseCallback):
    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            for name, value in info.get("safety/episode_reward_components", {}).items():
                self.logger.record_mean(f"reward_components/{name}", value)
        return True


def train_one(
    config_path: Path,
    variant: Variant,
    seed: int,
    timesteps: int,
    output_dir: Path,
) -> Path:
    config = load_config(config_path)
    run_dir = output_dir / variant / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "model.zip").exists():
        raise FileExistsError(f"Completed model already exists: {run_dir}. Use a new output directory.")
    (run_dir / "training_config.json").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")

    def build_env():
        env = make_environment(config, variant)
        return Monitor(env, filename=str(run_dir / "monitor.csv"))

    vec_env = DummyVecEnv([build_env])
    vec_env.seed(seed)
    model = PPO(
        "MlpPolicy",
        vec_env,
        seed=seed,
        verbose=1,
        tensorboard_log=str(run_dir / "tensorboard"),
        **config.ppo,
    )
    checkpoint = CheckpointCallback(
        save_freq=max(timesteps // 5, 1),
        save_path=str(run_dir / "checkpoints"),
        name_prefix=f"ppo_{variant}_{seed}",
    )
    model.learn(total_timesteps=timesteps, callback=[checkpoint, RewardDiagnosticsCallback()], progress_bar=False)
    model_path = run_dir / "model"
    model.save(model_path)
    vec_env.close()
    return model_path.with_suffix(".zip")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline and safety-aware PPO agents")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    parser.add_argument("--variant", choices=["baseline", "safety", "both"], default="both")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/models"))
    args = parser.parse_args()
    variants: list[Variant] = (
        ["baseline", "safety"]
        if args.variant == "both"
        else [cast(Variant, args.variant)]
    )
    for variant in variants:
        for seed in args.seeds:
            path = train_one(args.config, variant, seed, args.timesteps, args.output_dir)
            print(f"Saved {variant} seed {seed}: {path}")


if __name__ == "__main__":
    main()
