# V21: smaller PPO updates (training stability)

Prepared experiment, not a validated fix. V20 rewards, V19 observations,
physical-only masks, actions, traffic and the 100k budget are unchanged.
Only four PPO settings change; the reward is not touched.

## Evidence (V20 seed 22)

Evaluation `results/masking_trained_20261019T042555Z_820771`: deterministic
4/25 crashes (V19: 1/25), sampled 5/125 (V19: 6/125). All four deterministic
crashes are the same pattern: IDLE at 20 m/s, closing ~1.4 m/s on a slower
front vehicle for 56-135 steps, braking deficit charged every step, no SLOWER.

The reward already prefers braking. Exact replays branched at the start and
middle of each creep: over 20 steps (gamma 0.99), SLOWER-then-IDLE beats
IDLE-only by +0.5 to +7.8 under V20 rewards in 7 of 8 branch points (the
exception is the very start of scene 204, where braking early only costs speed).
A one-step view (SLOWER pays ~0.15 more comfort cost) is misleading. Discounting
that comfort cost (V8 `necessary_braking_comfort_factor`) moved these returns
by only ~+0.1, so it was not pursued.

The learned braking preference is unstable. `diagnose_v21_checkpoint_stability.py`
shows SLOWER-argmax share in those fixed states swinging 0-100% between 20k
checkpoints for both V19 and V20; V20's final update after the 100k
checkpoint dropped it to 0% in all four scenes. TensorBoard: V20 approx_kl
median 0.020, max 0.395, above 0.02 in 51% of updates (V19: 44%, max 0.094).
So the V20-vs-V19 deterministic gap is plausibly training noise, not a reward
effect.

## Change

| PPO | V20 | V21 |
|---|---|---|
| learning_rate | 3e-4 | 1e-4 |
| n_steps | 1024 | 2048 |
| batch_size | 64 | 128 |
| target_kl | none | 0.02 (SB3 stops epochs once approx_kl > 0.03) |

Same 100352 actual steps; checkpoints every 20000 steps remain.

Risks: slower learning may leave the policy undertrained at 100k (watch speed,
stopped time, episode length). Smaller updates reduce oscillation but do not
guarantee the right behaviour is learned. One seed cannot separate stability
from luck; seeds 11/33 remain necessary for a claim.

## Commands

From Final Project. Preflight: `.\.venv\Scripts\python.exe stable_ppo_experiment.py train --seeds 22 --check`

Train: `.\.venv\Scripts\python.exe stable_ppo_experiment.py train --seeds 22`

Stability probe (all checkpoints, V19/V20/V21):
`.\.venv\Scripts\python.exe diagnose_v21_checkpoint_stability.py`

Evaluate: `.\.venv\Scripts\python.exe stable_ppo_experiment.py evaluate --seeds 22`

Success needs both: braking preference in the creep states stays consistent
across later checkpoints, and the standard 150-episode evaluation does not
regress on crashes, stopping or speed. Do not select a checkpoint by
evaluation result; the final model is the one reported.

## Result (seed 22, final model)

Model `artifacts/models_v21_stable_ppo_100k/safety/seed_22` (100352 steps).
Evaluation `results/masking_trained_20261019T111000Z_69798e`, 150/150.

Stability: SLOWER argmax 97-100% in all four creep scenes at every checkpoint
(V20 final model: 0%). approx_kl median 0.0047, max 0.017 (V20: 0.020/0.395).

| | V19 | V20 | V21 |
|---|---|---|---|
| Deterministic crashes /25 | 1 | 4 | 0 |
| Sampled crashes /125 (per policy seed) | 6 (1,1,2,0,2) | 5 (1,2,1,0,1) | 0 (0,0,0,0,0) |
| Near-miss events (det / sampled) | 0.28 / 0.22 | 0.32 / 0.20 | 0.04 / 0.04 |
| Average speed m/s (det / sampled) | 17.5 / 18.8 | 19.3 / 19.6 | 18.4 / 18.2 |
| Stopped time | 0 | 0 | 0 |
| Mean abs jerk (det / sampled) | 1.57 / 5.76 | 0.71 / 3.35 | 1.81 / 2.77 |
| Sampled lateral requests / unsafe requests | 8.90 / 0.49 | 7.71 / 0.78 | 2.58 / 0.11 |
| Sampled unfinished reversals | 5.55 | 4.62 | 0.64 |

Interpretation limits: one training seed; development scenes reused, and the
V20/V21 diagnosis came from these same scenes. V21 is ~1 m/s slower than V20
and changes lanes much less (more conservative, not stopped). Because only PPO
settings changed, the contribution of the V20 reward terms themselves is not
isolated; a V19-reward + V21-PPO ablation would separate it. Seeds 11/33 and
a held-out scene set are needed before claiming the improvement generalizes.

## Result (seeds 11 and 33, final models)

Models `artifacts/models_v21_stable_ppo_100k/safety/seed_11` and `seed_33`
(100352 steps each). Evaluation `results/masking_trained_20261021T080624Z_35b168`,
300/300. Same 25 scenes and policy seeds as above. V19/V20 have seed 22 only.

| | V21 s11 | V21 s22 | V21 s33 | V21 total |
|---|---|---|---|---|
| Deterministic crashes /25 | 0 | 0 | 0 | 0/75 |
| Sampled crashes /125 (per policy seed) | 2 (0,0,0,1,1) | 0 | 0 | 2/375 |
| Near-miss events (det / sampled) | 0.04 / 0.06 | 0.04 / 0.04 | 0.04 / 0.10 | |
| Average speed m/s (det / sampled) | 18.1 / 18.2 | 18.4 / 18.2 | 18.3 / 18.2 | |
| Stopped time | 0 | 0 | 0 | |
| Mean abs jerk (det / sampled) | 1.33 / 2.61 | 1.81 / 2.77 | 1.33 / 2.39 | |
| Sampled lateral requests / unsafe requests | 4.48 / 0.17 | 2.58 / 0.11 | 1.72 / 0.30 | |
| Sampled unfinished reversals | 0.92 | 0.64 | 0.07 | |

For reference, V19/V20 seed 22: deterministic 1/25 and 4/25, sampled 6/125 and 5/125.

Both seed-11 crashes (policy seed 504 scene 410, 505 scene 412) are the same
kind: a sampled LANE_RIGHT into a lane already flagged unsafe
(`unsafe_lane_change_request`, no safe lateral escape), with effective
probability 0.002 and 0.017; the vehicle was otherwise cruising with no front
risk. These are tail samples of an action the policy itself ranks last, not the
V20 creep-without-braking pattern; that pattern did not recur in any seed.

Limits that remain: development scenes reused; no V19/V20 seeds 11/33, so the
cross-version comparison is still seed 22 only; V19-reward + V21-PPO ablation
and a held-out scene set still outstanding.
