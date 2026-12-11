# Safety-Aware PPO for Dense Autonomous Driving

This implementation supports *Developing Reward Mechanisms in Deep Reinforcement Learning for Enhanced Safety in Dense Autonomous Driving*. It makes a controlled comparison between:

1. **Baseline PPO** using HighwayEnv's default highway reward.
2. **Safety-aware PPO** using a modular reward for collision avoidance, near-miss risk, Time Headway, lane stability, appropriate speed, acceleration and jerk.

Both variants use the same dense-traffic configuration, PPO architecture, training seeds and evaluation seeds. The risk monitor is independent from the learning reward, so a high episode reward cannot hide unsafe behaviour.

## Final version and retained evidence

The final proposed configuration is **V21**, the matched baseline is **V23**, and **V22** is the development-only reward ablation. Use these entry points for the report experiment:

- Demonstration: `python -m safety_aware_driving.world3d.server` (loads V21; see the commands below).
- V21 training/evaluation: `stable_ppo_experiment.py`; final validation: `final_validation.py`.
- V23 training/evaluation/validation/comparison: `fair_baseline_experiment.py`.
- V22 ablation: `reward_ablation_experiment.py`.
- Final configurations: `configs/v21_stable_ppo/` and `configs/v22_v19_reward_stable_ppo/`.
- Final model folders: `artifacts/models_v21_stable_ppo_100k/`, `artifacts/models_v22_v19_reward_stable_ppo_100k/`, and `artifacts/models_v23_fair_baseline_100k/`.
- Main evidence: `results/final_validation_v21/`, `results/final_validation_v23_baseline/`, and `results/fair_baseline_comparison_v21_v23.json`. The completed V21/V22/V23 development runs also remain in `results/`.

On 20 November 2026, superseded models, old experiments, interrupted runs, old interfaces and their obsolete diagnostics were moved to the sibling directory `../fail version/`. Every moved file was SHA256-verified and is listed in its `archive_manifest.json`; nothing was deleted. The folder name is an archive label, not a claim that every archived experiment failed.

Shared helpers with historical names (`masking_experiment.py`, `risk_features_experiment.py`, `v14_budget_experiment.py`) remain because the final experiment scripts import them. Historical configuration files remain for regression tests and reproducibility. The generic `train.py`, `evaluate.py`, `experiment.json` and smoke examples below are pipeline examples; they do not reproduce V21/V23. Use the final experiment commands documented in `V21_EXPERIMENT.md`, `V22_EXPERIMENT.md`, `V23_EXPERIMENT.md` and `FINAL_VALIDATION.md` for those results.

## Project layout

- `src/safety_aware_driving/risk.py` - TTC, THW and near-miss calculations.
- `src/safety_aware_driving/envs.py` - independent monitor and multi-objective reward wrapper.
- `src/safety_aware_driving/train.py` - multi-seed PPO training.
- `src/safety_aware_driving/evaluate.py` - paired evaluation, CSV summaries and plots.
- `configs/experiment.json` - dense traffic, safety thresholds, reward weights and PPO hyperparameters.
- `configs/smoke.json` - small, fast configuration for pipeline verification only.
- `vendor/HighwayEnv` - official Farama Foundation GitHub source.
- `vendor/stable-baselines3` - official DLR-RM Stable-Baselines3 GitHub source containing PPO.
- `UPSTREAM.md` - official URLs and exact tested Git commit IDs.

## Setup on Windows PowerShell

```powershell
cd "path\to\Final Project"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

Run these commands from the cloned project folder. No PowerShell activation or launcher script is required. If `py -3.12` is unavailable, use a compatible Python 3.10 or newer installation. In the experiment guides, replace `python` with `.\.venv\Scripts\python.exe` when running without activation.

## Quick verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -c "from safety_aware_driving.config import load_config; from safety_aware_driving.envs import make_environment; c=load_config('configs/experiment.json'); e=make_environment(c,'safety'); o,i=e.reset(seed=1); print(o.shape); e.close()"
```

## 3D presentation showcase

```powershell
.\.venv\Scripts\python.exe -m safety_aware_driving.world3d.server
```

Opens `http://localhost:8600` (Three.js is loaded from the jsDelivr CDN, so the presenting computer needs internet). The page shows the final V21 model driving in 3D:

- **Scene:** Highway (5 min) and City (3 min, traffic lights and junction turns).
- **City:** 14 signalised crossroads; at 3 the AI car turns left and at 3 it turns right into the cross avenue, while the avenue it came along carries straight on. Every arm has a zebra crossing, stop line and its own signals; junction traffic goes straight on or turns left with the lights. Because HighwayEnv always has four lanes, all four lanes turn together, so turning junctions are as wide as the turning radius, with rounded kerb islands at the corners.
- **Highway:** 10 km of Malaysian expressway laid out to 110 km/h design rules: bends of 900-2200 m radius with clothoid transitions and up to 6% banking, a vertical profile smoothed from the hills (grades up to 4.5%) with cuttings and embankments, hard shoulder, concrete median barrier, guardrails, monsoon drains, three overpasses, a diamond interchange (KELUAR 214) with slip roads, KM posts, 110 km/h signs, oil palm estates and jungle.
- **Weather (Malaysia):** Clear, Monsoon downpour, Haze (jerebu), Night downpour.
- **Highway event:** sudden braking, cut-in, stopped vehicle, slowdown (the validation cases), and an accident: two crashed cars blocking the AI car's lane and the next one about 220 m ahead, with hazard lights and cones (presentation case only; not part of the fixed validation protocol). Picking an event sets a scene number where that event's vehicle is in range; on other scenes sudden braking and cut-in may never fire.
- **Safety guard (rule):** optional on the highway, always on in the city. Brakes when time-to-collision with a visible car ahead is under 3 s; at walking pace in a queue it keeps 8 m and blocks only "Faster", so the model can still change lanes.
- **Mouse:** drag the view to look along the road (up to 450 m ahead or 200 m behind; it follows the bends and moves with the AI car), right-drag or Shift-drag to rotate, wheel to zoom, double-click or **Back to AI car** to return.

What is real and what is display (`src/safety_aware_driving/world3d/`):

- HighwayEnv still simulates a straight 4-lane road; curves and hills bend it in 3D (road-aligned coordinates), so V21 receives exactly its trained inputs.
- Real effects: slopes add gravity to the AI car; grip (rain 0.45 g, dry 0.8 g) caps every car's braking and acceleration; a curve above the grip limit is a loss-of-grip crash; rain, haze, night and hill crests limit which cars the model can see (the safety monitor keeps the true values).
- Rule layer, shown in the HUD whenever it overrides V21: red/amber lights, stopped queues, no lane changes inside junctions, the 54 km/h city limit, curve speed, and the optional time-to-collision guard. In retuned scenes (bad weather, city, accident) traffic cars do not crash into each other, as in HighwayEnv's fast variant; collisions involving the AI car always count.
- Scenery traffic (oncoming lanes, cross streets) is drawn only and is not simulated. The display is mirrored for left-hand traffic.

Outcome of each showcase run (model seed 22, scenes 7000/7001, one run each, 2026-10-22). These are demonstrations, not statistics; the final validation covers many scenes.

| Scene and weather | V21 alone | V21 + safety guard |
|---|---|---|
| Highway, clear (5 min) | Completed, 17.5 m/s, 0 near misses | — |
| Highway, monsoon downpour | Rear-end collision at 33 s | Completed, 14.1 m/s, guard braked 13 times |
| Highway, haze (60 m sight) | Rear-end collision at 32 s | Completed, 14.8 m/s, guard braked 9 times |
| Highway, night downpour | Rear-end collision at 32 s | Completed, 13.3 m/s, guard braked 24 times |
| Highway, clear + sudden braking (scene 7010, fires at 25 s) | Completed | Completed |
| Highway, clear + cut-in (scene 7003, fires at 8 s) | Completed | Completed |
| Highway, clear + stopped vehicle (scene 7000) | Completed | Completed |
| Highway, clear + traffic slowdown (scene 7000, fires at 8 s) | Completed | Completed |
| Highway, clear + accident (scene 7000) | Completed (already in an open lane when it reached the wrecks) | Completed |
| Highway, clear + accident (scene 7002) | Collision at 18 s: queues behind cars stopped for the wrecks and creeps into them | No collision, but waits behind the queue for the whole run (never changes lane) |
| City, clear (3 min, rule layer always on) | — | Completed, 6.0 m/s (red lights and queues) |
| City, monsoon downpour | — | Completed, 5.3 m/s |
| City, night downpour | — | Completed, 5.3 m/s |

Reading: in the conditions it was trained for, V21 drives safely on its own. In rain, haze and darkness it closes on slower traffic without braking (shorter sight, weaker brakes, slower traffic — none seen in training) — the same weakness as the sudden-braking and stopped-vehicle validation cases. The rule-based guard prevents those collisions.

Stop it with `Ctrl+C`. In VS Code, **Terminal > Run Task > SafeDrive: Run 3D Showcase** starts the same server. Earlier interfaces are archived in `../fail version/archive/old_ui_20261021/` and `../fail version/archive/streamlit_showcase_20261021/`.

## Train the controlled experiment

Run a short end-to-end trial first:

```powershell
.\.venv\Scripts\python.exe train.py --config configs/smoke.json --variant both --seeds 11 --timesteps 128 --output-dir artifacts/smoke_models
```

The smoke configuration is only for checking the pipeline. Use `configs/experiment.json` for the IR experiment.

Run the main multi-seed experiment:

```powershell
.\.venv\Scripts\python.exe train.py --variant both --seeds 11 22 33 --timesteps 100000
```

Models, monitor logs, TensorBoard logs and checkpoints are written under `artifacts/models/`.

## Evaluate and compare

```powershell
.\.venv\Scripts\python.exe evaluate.py --training-seeds 11 22 33 --evaluation-seeds 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119
```

The `results/` folder will contain:

- `episode_results.csv` - one row per model and evaluation seed.
- `summary.csv` - mean and standard deviation for each variant.
- `comparison.png` - baseline-versus-safety plots.

Reported IR metrics include collision rate, collision-free episode rate, near-miss events, TTC, THW, lane-change frequency, average speed, mean absolute acceleration, mean absolute jerk and episode reward.

## Reward definition

The safety-aware reward is a weighted sum:

```text
R = collision penalty
  + TTC near-miss penalty
  + unsafe-THW penalty
  + lane-change penalty
  + target-speed reward
  + acceleration penalty
  + jerk penalty
```

All weights and thresholds are kept in `configs/experiment.json`. They are initial research settings, not proof of real-world safety. Tune them using repeated simulation experiments while keeping all non-reward conditions fixed.

## Reproducibility notes

- Training randomness and traffic randomness are controlled with explicit seeds.
- Baseline and safety-aware models share the same environment and PPO settings.
- Evaluation uses deterministic actions and paired traffic seeds.
- This is a simulation prototype only; it is not suitable for controlling a real vehicle.

## Upstream sources

- HighwayEnv: https://github.com/Farama-Foundation/HighwayEnv
- Stable-Baselines3 PPO: https://github.com/DLR-RM/stable-baselines3

## GitHub package contents

The repository includes source code, tests, configurations, vendored dependency source and licenses, the final V21/V22/V23 model files, training metadata, and experiment result summaries. Local virtual environments, caches, intermediate checkpoints, TensorBoard event files, runtime data, and large per-step `results/**/traces/` files are excluded. The full traces remain in the original local project and can be regenerated with the documented evaluation commands.
