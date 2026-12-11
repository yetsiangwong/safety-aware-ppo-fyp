# V23: fair baseline for the final model (V21)

Baseline, not a candidate. IR 3.1.3.6, 3.2.16 and 4.5 require the baseline and
the proposed system to share observations, PPO settings, training budget and
test scenes. The only baseline so far is V4 (36.7% vs 18.3% collisions,
`results/v4_final_test`), which differs from V21 in observations (no risk,
adjacent-lane, manoeuvre or longitudinal features), PPO settings (lr 3e-4,
n_steps 1024, batch 64, no target_kl), plain PPO without the physical lane mask,
and scenes. So it cannot show that V21's result comes from the safety reward.

V23 trains with highway-env's default reward and keeps everything else from V21.

| | V21 (proposed) | V23 (baseline) |
|---|---|---|
| Training reward | safety-aware reward engine (`reward` block) | highway-env default (`collision_reward` -1, `right_lane_reward` 0.1, `high_speed_reward` 0.4 over 20-30 m/s, normalized) |
| Config file | `configs/v21_stable_ppo` | same file, unchanged |
| Observations (112) | V19 features | same |
| Action / mask | DiscreteMetaAction, physical lane mask, MaskablePPO | same |
| PPO | lr 1e-4, n_steps 2048, batch 128, target_kl 0.02 | same |
| Budget / seeds | 100352 steps; seeds 22, 11, 33 | same |
| Evaluation monitor | safety monitor (TTC, THW, near miss, jerk, ...) | same |

The variant only selects which reward PPO receives
(`SafetyAwareRewardWrapper.step`: `baseline` returns the highway-env reward);
risk monitoring and observations run identically. `tests/test_fair_baseline.py`
checks that both variants give identical observations on the same rollout and
that only the reward differs. Models go to
`artifacts/models_v23_fair_baseline_100k/baseline/seed_*`, and their
`masking_metadata.json` records `reward_variant: baseline`; evaluation refuses a
model without it.

What it isolates: the contribution of the safety-aware reward engine, given the
V21 observations and mask. It does not separate the observation features (V15-V19
history covers those). Mask and risk observations are physical/sensing inputs,
not rewards, so both arms get them.

## Evaluation (same as V21)

1. Development protocol: 25 scenes (200-204, 400-419) x (1 deterministic + 5
   stochastic, policy seeds 501-505) per training seed, 150 episodes per seed.
   V21 results: `results/masking_trained_20261019T111000Z_69798e` (seed 22) and
   `results/masking_trained_20261021T080624Z_35b168` (seeds 11, 33).
2. Final validation protocol (`FINAL_VALIDATION.md`): unseen scenes 7000-7029
   normal dense traffic (5 min) and 7100-7119 for the four scripted cases, final
   `model.zip`, deterministic, 330 episodes. V21 results:
   `results/final_validation_v21`. These scenes were already used once for V21,
   but nothing was tuned on them and V21 is frozen, so both arms see them under
   the same conditions.

`compare` pairs episodes by training seed and scene (and policy seed for
stochastic runs), reports both arms' collisions, speed, near misses, jerk and lane
changes, and an exact McNemar test on the discordant collision pairs. In the
scripted cases whether the event fires depends on the ego, so those pairs are
indicative only.

## Reading the result

Decide this before looking at the numbers:

- V23 clearly more collisions than V21 (normal traffic and the development
  protocol), at similar speed: the safety reward contributes to safety, beyond
  observations, mask and PPO settings. This is the IR objective 3 claim.
- V23 similar to V21: the improvement over V4 comes mostly from observations,
  mask and stable PPO, not the reward engine. Report it as such.
- V23 safer but much slower or stalled: a speed-safety trade-off, not a win for
  either; report both sides.

Three training seeds are few; a difference of one or two collisions is not
evidence either way. Report every seed and repeat; no best-run selection.

## Commands

From Final Project. Training needs CUDA and about the same time as V21 per
seed; use one Terminal tab per seed.

Preflight (writes nothing): `.\.venv\Scripts\python.exe fair_baseline_experiment.py train --seeds 22 --check`

Train: `.\.venv\Scripts\python.exe fair_baseline_experiment.py train --seeds 22` (likewise 11, 33)

Development evaluation (after all three are trained; note the printed `Output:` folder):
`.\.venv\Scripts\python.exe fair_baseline_experiment.py evaluate --seeds 22 11 33`

Final validation protocol (resumable; one tab per seed is fine):
`.\.venv\Scripts\python.exe fair_baseline_experiment.py validate --seeds 22` (likewise 11, 33), then
`.\.venv\Scripts\python.exe fair_baseline_experiment.py validate --summary`
Output: `results/final_validation_v23_baseline/`.

Comparison: `.\.venv\Scripts\python.exe fair_baseline_experiment.py compare --v23-dev <Output folder from evaluate>`
Output: `results/fair_baseline_comparison_v21_v23.json`.

## Runs

Training completed 2026-10-26: seeds 22, 11, 33, 100352 steps each,
`reward_variant: baseline`, status SUCCEEDED.

Development evaluation started 2026-10-26, one folder per seed (resume with `--resume <folder>`):
seed 22 `results/masking_trained_20261026T043252Z_47c23e`, seed 11
`results/masking_trained_20261026T043253Z_bdb62d`, seed 33
`results/masking_trained_20261026T043254Z_7ea806`. Final validation started the
same day into `results/final_validation_v23_baseline/`.

Comparison once all finish:
`.\.venv\Scripts\python.exe fair_baseline_experiment.py compare --v23-dev results/masking_trained_20261026T043252Z_47c23e results/masking_trained_20261026T043253Z_bdb62d results/masking_trained_20261026T043254Z_7ea806`

## Results (completed 2026-10-26)

All 450 development and 330 final-validation episodes ran. Files:
`results/fair_baseline_comparison_v21_v23.json` (comparison),
`results/final_validation_v23_baseline/summary.json`. Paired by training seed
and scene; p is the exact McNemar test on discordant collision pairs.

### Final validation, unseen scenes 7000+, deterministic, 3 seeds

| Case | Collisions V21 | Collisions V23 | Only V23 / only V21 crashed | p | Speed m/s V21 / V23 |
|---|---|---|---|---|---|
| Normal dense traffic, 5 min | **5/90** | 48/90 | 46 / 3 | <0.001 | 19.49 / 19.27 |
| Sudden braking ahead | 21/60 | 38/60 | 27 / 10 | 0.008 | 17.72 / 17.34 |
| Aggressive cut-in | 5/60 | 7/60 | 7 / 5 | 0.77 | 18.17 / 17.34 |
| Stopped vehicle in lane | 31/60 | **18/60** | 9 / 22 | 0.029 | 15.27 / 16.95 |
| Traffic slowdown | **0/60** | 51/60 | 51 / 0 | <0.001 | 15.32 / 15.20 |

Normal dense traffic, other metrics (V21 / V23): near misses per minute
0.04 / 1.62; median minimum TTC 11.3 / 0.3 s; episodes with stopped time 0 / 90;
mean absolute jerk 0.41 / 6.87 m/s^3; completed lane changes per minute
0.14 / 1.28. V23 fails three of the four acceptance criteria (collisions,
stalled, near misses); V21 fails only collisions.

Sudden-brake and cut-in events fired more often for V23 (42 vs 29, 33 vs 21)
because firing depends on the ego, so those two rows are indicative only.

### Development protocol, scenes 200-204 and 400-419, 3 seeds

| | V21 | V23 | Only V23 / only V21 | p |
|---|---|---|---|---|
| Deterministic collisions | 0/75 | 2/75 | 2 / 0 | 0.50 |
| Stochastic collisions | 2/375 | 13/375 | 13 / 2 | 0.007 |
| Near-miss events (det / sampled) | 0.04 / 0.07 | 1.12 / 0.70 | | |
| Average speed m/s (det / sampled) | 18.28 / 18.21 | 17.43 / 17.28 | | |
| Mean abs jerk (det / sampled) | 1.49 / 2.59 | 7.37 / 11.18 | | |

### What the baseline does

V23's mean speed (19.3 m/s) hides stop-and-go driving: in a typical normal
episode (seed 11, scene 7001) it brakes to a standstill (target speed 0) about
every 25 s and then accelerates to 30 m/s; 19% of steps are below 1 m/s, the
median speed is 27.5 m/s. Every one of its 330 validation episodes contains
stopped time. Of its 48 normal-traffic collisions, 41 happen with TTC below 3 s
to the vehicle ahead and 7 during a lane change; all 5 V21 collisions are the
known creep-without-braking case.

### Reading (rule fixed above)

The first outcome holds: at similar mean speed, the baseline crashes far more
in normal dense traffic (48 vs 5), in traffic slowdowns (51 vs 0), after sudden
braking ahead (38 vs 21), and with sampled actions on the development scenes
(13 vs 2), with far more near misses, jerk and stopped time. With observations,
mask, PPO settings, budget, seeds and scenes held equal, this difference is
attributable to the safety-aware reward. IR objective 3 is supported.

Exception: V21 is worse with a stopped vehicle in its lane (31 vs 18, p=0.029).
V21 approaches at speed and brakes too late (median minimum TTC 0.07 s); the
baseline's habit of braking to a standstill likely helps it here. This is a real
V21 weakness, consistent with the creep-without-braking failures in
FINAL_VALIDATION.md, and should be reported as such, not explained away.
Cut-in shows no difference.

Limits: three training seeds; the validation scenes were used once before for
V21 (frozen, nothing tuned on them); the result covers the reward engine given
V21's observations and mask, not each reward term (V22 covers the two V20 terms).

Shared code change: `masking_experiment.VARIANT` (default `safety`, so V13-V22
behaviour is unchanged) selects the training reward and the model subfolder.
