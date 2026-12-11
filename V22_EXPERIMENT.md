# V22: reward ablation (V19 rewards + V21 PPO)

Ablation, not a new candidate. V21 changed only PPO settings on top of V20, so
its gains could come from the smaller PPO updates alone, or need the two V20
reward terms. V22 removes those two terms and keeps everything else from V21.

| | V19 | V20 | V21 | V22 |
|---|---|---|---|---|
| braking_response_deficit / unsafe_corridor_exposure | - | -0.15 / -0.15 | -0.15 / -0.15 | - |
| PPO (lr, n_steps, batch, target_kl) | 3e-4, 1024, 64, none | 3e-4, 1024, 64, none | 1e-4, 2048, 128, 0.02 | 1e-4, 2048, 128, 0.02 |

Config `configs/v22_v19_reward_stable_ppo` = V19 config with V21's `ppo` block;
it differs from V21 only by the two reward keys. Without those keys the
environment does not compute either term (`tests/test_reward_ablation.py`).
Observations, physical-only masks, actions, traffic, 100352 steps and the 20k
checkpoints are unchanged. Seeds 22, 11, 33, same as V21.

## Reading the result

- V22 close to V21 (0/75 deterministic crashes, few sampled crashes, no creep
  without braking): the improvement comes from stable PPO; the V20 reward terms
  are not needed for it.
- V22 clearly worse than V21, especially V20-style creep crashes (IDLE while
  closing on a slower vehicle): the V20 terms matter once training is stable.

Compare the same seeds and the same 150 episodes per seed. Three seeds are still
few; a difference of one or two sampled crashes is not evidence either way.

## Commands

From Final Project. Preflight: `.\.venv\Scripts\python.exe reward_ablation_experiment.py train --seeds 22 --check`

Train: `.\.venv\Scripts\python.exe reward_ablation_experiment.py train --seeds 22`
(likewise 11, 33)

Evaluate: `.\.venv\Scripts\python.exe reward_ablation_experiment.py evaluate --seeds 22 11 33`

## Run log

- 2026-10-21 18:33: seeds 22/11/33 started in parallel; all three were killed at
  16384 steps (19:06) when a Codex app update replaced the Python runtime the
  venv was built on. Kept as `safety/seed_*_interrupted_20261021` (not used).
- 2026-10-22: venv moved to a stable copy of the same Python; all three seeds
  retrained from scratch.
- 2026-10-22 14:05: evaluation started as one run, stopped after 3 episodes and
  restarted as one run per seed so the three run in parallel. The stopped run is
  kept as `results/masking_trained_20261022T060426Z_5c7364_interrupted_split_by_seed`
  (not used).

## Results (2026-10-22)

Same 25 development scenes (200-204, 400-419) x (1 deterministic + 5 sampled
runs, policy seeds 501-505) per seed as V21. V22:
`results/masking_trained_20261022T060538Z_0fe627` (seed 22), `..._060541Z_178618`
(11), `..._060544Z_1328f9` (33). V21: `masking_trained_20261019T111000Z_69798e`
(22), `masking_trained_20261021T080624Z_35b168` (11, 33).

| | V21 deterministic | V22 deterministic | V21 sampled | V22 sampled |
|---|---|---|---|---|
| Collisions | 0 / 75 | 0 / 75 | 2 / 375 (seed 11) | 5 / 375 (all seed 22) |
| Mean speed (m/s) | 18.28 | 18.74 | 18.21 | 18.65 |
| Near misses / min | 0.04 | 0.08 | 0.067 | 0.064 |
| Completed lane changes / min | 0.51 | 0.56 | 1.44 | 0.77 |
| Mean abs jerk (m/s^3) | 1.49 | 1.05 | 2.59 | 2.80 |
| Median minimum TTC (s) | 17.7 | 15.7 | 11.7 | 11.6 |
| Stalled episodes | 0 | 0 | 0 | 0 |

Every collision in both models comes from a sampled lane change into an
occupied gap. The policy gave that lane change a probability of 0.3% or less,
so the deterministic policy never chose it. Neither model has a creep-without-
braking collision in these 60 s scenes. 2 vs 5 sampled collisions is not a
real difference (two-sided Fisher exact test p = 0.45).

Reading, as planned above: V22 is close to V21. On this evaluation the gain from
V20 to V21 comes from the smaller PPO updates; the two V20 reward terms are not
shown to be needed. Limit: the 60 s development scenes did not reveal the
creep-without-braking failure that the 5-minute held-out validation found in
V21 (FINAL_VALIDATION.md), so this ablation cannot say whether the V20 terms
reduce it. V21 remains the final model; V22 was not run on the held-out scenes.
