from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from stable_baselines3 import PPO

from .config import load_config
from .envs import Variant, make_environment


def evaluate_model(
    model_path: Path,
    config_path: Path,
    variant: Variant,
    training_seed: int,
    evaluation_seeds: list[int],
    trace_dir: Path | None = None,
    *,
    deterministic: bool = True,
    policy_seed: int | None = None,
    device: str = "auto",
    mask_mode: str = "none",
    loaded_model=None,
    case: str | None = None,
    duration_s: float | None = None,
) -> list[dict[str, object]]:
    if not deterministic and policy_seed is None:
        raise ValueError("Stochastic evaluation requires an explicit policy_seed")
    config = load_config(config_path)
    if duration_s is not None:
        config.environment["duration"] = duration_s
    if mask_mode not in ("none", "posthoc", "trained"):
        raise ValueError("Unknown mask_mode")
    from .masking import checkpoint_uses_mask
    if checkpoint_uses_mask(model_path) and mask_mode != "trained":
        raise ValueError("Mask-trained checkpoint requires mask_mode='trained'; use masking_experiment.py")
    if loaded_model is not None:
        model = loaded_model
    elif mask_mode == "trained":
        from sb3_contrib import MaskablePPO
        model = MaskablePPO.load(model_path, device=device)
    else:
        model = PPO.load(model_path, device=device)
    rows: list[dict[str, object]] = []
    for evaluation_seed in evaluation_seeds:
        env = make_environment(config, variant)
        if case is not None:
            from .scenarios import ScenarioWrapper
            env = ScenarioWrapper(env, case)
        observation, _ = env.reset(seed=evaluation_seed)
        if not deterministic:
            # Seed only policy sampling, independently from the environment seed.
            torch.manual_seed((int(policy_seed) * 1000003 + evaluation_seed) % (2**63 - 1))
        done = False
        episode_reward = 0.0
        steps = collisions = near_misses = lane_changes = 0
        speeds: list[float] = []
        ttcs: list[float] = []
        thws: list[float] = []
        accelerations: list[float] = []
        jerks: list[float] = []
        totals: dict[str, float] = {}
        unsafe_requests = 0
        lateral_requests = 0
        invalid_requests = max_invalid_streak = 0
        trace: list[dict[str, object]] = []
        maneuver_counts = {name: 0 for name in ('completed_lane_change',
            'target_lane_change', 'unfinished_target_change', 'unfinished_reversal')}
        while not done:
            mask_info = {}
            if mask_mode == "none":
                action, _ = model.predict(observation, deterministic=deterministic)
            else:
                from .masking import select_action
                action, mask_info = select_action(model, observation, env, mask_mode, deterministic)
            observation, reward, terminated, truncated, info = env.step(action)
            info.update(mask_info)
            done = terminated or truncated
            episode_reward += reward
            steps += 1
            collisions = max(collisions, int(bool(info.get("crashed", False))))
            near_misses += int(bool(info["safety/near_miss_event"]))
            lane_changes += int(bool(info["safety/lane_change_event"]))
            for name in maneuver_counts:
                maneuver_counts[name] += int(bool(info.get(f'safety/{name}_event', False)))
            speeds.append(float(info["speed"]))
            ttc = float(info["safety/ttc_s"])
            thw = float(info["safety/thw_s"])
            if isfinite(ttc):
                ttcs.append(ttc)
            if isfinite(thw):
                thws.append(thw)
            accelerations.append(abs(float(info["safety/acceleration_mps2"])))
            jerks.append(abs(float(info["safety/jerk_mps3"])))
            unsafe_requests += int(info["safety/unsafe_lane_change_request"])
            lateral_requests += int(bool(info.get('safety/lane_change_requested', False)))
            invalid_requests += int(info.get("safety/invalid_lane_change_request", False))
            max_invalid_streak = max(max_invalid_streak, int(info.get("safety/invalid_lane_change_streak", 0)))
            components = info["safety/reward_components"]
            for name, value in components.items():
                totals[name] = totals.get(name, 0.0) + float(value)
            if trace_dir is not None:
                trace.append({
                    "step": steps, "action": int(action), "reward": float(reward),
                    "crashed": bool(info.get("crashed", False)),
                    "speed_mps": float(info["speed"]),
                    **{key: value for key, value in info.items()
                       if key.startswith(("safety/", "scenario/")) and not isinstance(value, dict)},
                    **{f"reward/{key}": value for key, value in components.items()},
                })
        env.close()
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(trace).to_csv(
                trace_dir / f"{variant}_train_{training_seed}_eval_{evaluation_seed}.csv", index=False
            )
        elapsed_s = steps / float(config.environment["policy_frequency"])
        rows.append(
            {
                "variant": variant,
                "training_seed": training_seed,
                "evaluation_seed": evaluation_seed,
                "steps": steps,
                "collision": collisions,
                "collision_free": 1 - collisions,
                "near_miss_events": near_misses,
                "minimum_ttc_s": min(ttcs, default=float("nan")),
                "mean_ttc_s": _mean(ttcs),
                "minimum_thw_s": min(thws, default=float("nan")),
                "mean_thw_s": _mean(thws),
                "lane_changes": lane_changes,
                "lane_boundary_crossings": lane_changes,
                **{f'{name}_count': value for name, value in maneuver_counts.items()},
                "completed_lane_changes_per_minute": maneuver_counts['completed_lane_change'] * 60 / elapsed_s,
                "lateral_requests": lateral_requests,
                "maneuver_metric_version": info.get('safety/maneuver_metric_version'),
                "average_speed_mps": _mean(speeds),
                "stopped_time_fraction": sum(speed < 1.0 for speed in speeds) / steps,
                "slow_time_fraction": sum(speed < 10.0 for speed in speeds) / steps,
                "estimated_distance_m": sum(speeds) / float(config.environment["policy_frequency"]),
                "mean_abs_acceleration_mps2": _mean(accelerations),
                "mean_abs_jerk_mps3": _mean(jerks),
                "episode_reward": episode_reward,
                "elapsed_s": elapsed_s,
                "near_misses_per_minute": near_misses * 60 / elapsed_s,
                "lane_changes_per_minute": lane_changes * 60 / elapsed_s,
                "unsafe_lane_change_requests": unsafe_requests,
                "invalid_lane_change_requests": invalid_requests,
                "invalid_lane_change_fraction": invalid_requests / steps,
                "max_invalid_lane_change_streak": max_invalid_streak,
                **{f"reward_total_{key}": value for key, value in totals.items()},
                **({"case": case, "case_triggered": bool(info["scenario/triggered"]),
                    "case_trigger_step": info["scenario/trigger_step"]} if case is not None else {}),
            }
        )
        print(f"Evaluated {variant} train={training_seed} eval={evaluation_seed}: "
              f"collision={collisions}, duration={elapsed_s:.1f}s", flush=True)
    return rows


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def save_results(rows: list[dict[str, object]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "episode_results.csv", index=False)
    metrics = [
        "collision",
        "collision_free",
        "near_miss_events",
        "minimum_ttc_s",
        "minimum_thw_s",
        "lane_changes",
        "average_speed_mps",
        "mean_abs_acceleration_mps2",
        "mean_abs_jerk_mps3",
        "episode_reward",
    ]
    summary = frame.groupby("variant")[metrics].agg(["mean", "std"])
    summary.to_csv(output_dir / "summary.csv")
    extra_metrics = [name for name in frame.columns if name.startswith("reward_total_")]
    extra_metrics += [name for name in (
        "elapsed_s", "near_misses_per_minute", "lane_changes_per_minute",
        "unsafe_lane_change_requests",
        "stopped_time_fraction", "slow_time_fraction", "estimated_distance_m",
    ) if name in frame.columns]
    frame.groupby(["variant", "training_seed"])[metrics + extra_metrics].agg(
        ["mean", "std"]
    ).to_csv(output_dir / "per_seed_summary.csv")
    frame.groupby("variant")[metrics + extra_metrics].agg(["mean", "std"]).to_csv(
        output_dir / "diagnostics_summary.csv"
    )
    sns.set_theme(style="whitegrid")
    plot_metrics = [
        "collision",
        "near_miss_events",
        "minimum_ttc_s",
        "minimum_thw_s",
        "lane_changes",
        "average_speed_mps",
        "mean_abs_acceleration_mps2",
        "episode_reward",
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for metric, axis in zip(plot_metrics, axes.flat):
        sns.barplot(data=frame, x="variant", y=metric, errorbar="sd", ax=axis)
        axis.set_title(metric.replace("_", " ").title())
    fig.suptitle("Baseline PPO vs Safety-Aware PPO", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_dir / "comparison.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PPO models using the IR safety metrics")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument(
        "--baseline-model-dir",
        type=Path,
        help="Optional directory containing baseline/seed_*/model.zip; overrides --model-dir for baseline.",
    )
    parser.add_argument(
        "--safety-model-dir",
        type=Path,
        help="Optional directory containing safety/seed_*/model.zip; overrides --model-dir for safety.",
    )
    parser.add_argument("--training-seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--evaluation-seeds", type=int, nargs="+", default=list(range(100, 120)))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--save-traces", action="store_true", help="Save per-step risk and reward CSVs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation_config.json").write_text(args.config.read_text(encoding="utf-8"), encoding="utf-8")
    (args.output_dir / "evaluation_arguments.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    rows: list[dict[str, object]] = []
    for variant in ("baseline", "safety"):
        for training_seed in args.training_seeds:
            variant_dir = (
                args.baseline_model_dir
                if variant == "baseline" and args.baseline_model_dir is not None
                else args.safety_model_dir
                if variant == "safety" and args.safety_model_dir is not None
                else args.model_dir
            )
            path = variant_dir / variant / f"seed_{training_seed}" / "model.zip"
            if not path.exists():
                raise FileNotFoundError(f"Missing trained model: {path}")
            rows.extend(
                evaluate_model(
                    path,
                    args.config,
                    variant,
                    training_seed,
                    args.evaluation_seeds,
                    args.output_dir / "traces" if args.save_traces else None,
                )
            )
    save_results(rows, args.output_dir)
    print(f"Wrote evaluation outputs to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
