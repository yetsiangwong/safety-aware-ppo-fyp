# Final validation: V21 on unseen scenes

Decision under test: V21 (V20 rewards + smaller PPO updates) is the final
proposed model. It was fixed before this test; V22 is an ablation only and is
not a candidate. The models are the three final `model.zip` files
(`artifacts/models_v21_stable_ppo_100k/safety/seed_{11,22,33}`), with no checkpoint
selection. Policy: deterministic, physical lane mask, as in the demo.

## Protocol (fixed before running)

| Part | Scenes | Length | Episodes |
|---|---|---|---|
| Normal dense traffic (trained setting) | 7000-7029 | 5 min | 30 x 3 seeds |
| Sudden braking ahead | 7100-7119 | 60 s | 20 x 3 |
| Aggressive cut-in | 7100-7119 | 60 s | 20 x 3 |
| Stopped vehicle in lane | 7100-7119 | 60 s | 20 x 3 |
| Traffic slowdown | 7100-7119 | 60 s | 20 x 3 |

Scenes 7000+ were never used in any evaluation (all earlier evaluations used
100-119, 200-204 and 400-419; training draws its own random scenes). Case
definitions are in `src/safety_aware_driving/scenarios.py`; they only change
surrounding vehicles and map to IR survey concerns (sudden braking, dangerous
lane changes, stopped traffic, dense slow traffic). Metrics come from the same
`evaluate_model` monitor as every earlier evaluation.

Acceptance in normal dense traffic (all must hold over the 90 runs):
0 collisions; no episode with stopped time (speed < 1 m/s); mean speed at least
17 m/s; at most 0.1 near misses per minute.

Scripted cases are stress tests outside the training distribution. Each one
reports collisions after the event fired, among the episodes where it fired.
They are not used to pick a model or tune anything. Development probes on
scenes 200-202 (before this run) showed both sudden-braking crashes and two of
three stopped-vehicle crashes could be avoided by braking in time, so a
collision there is a model weakness, not an impossible case.

## Commands

From Final Project (one window per seed so an interruption only affects one):
`.\.venv\Scripts\python.exe final_validation.py run --seeds 22` (likewise 11, 33).
Rerunning the same command resumes. Then
`.\.venv\Scripts\python.exe final_validation.py summary`.
Output: `results/final_validation_v21/`.

## Results (completed 2026-10-22)

All 330 episodes ran (90 normal, 240 scripted). Full table: `results/final_validation_v21/summary.json`.

### Normal dense traffic, 5 minutes, unseen scenes 7000-7029

| Seed | Episodes | Collisions | Mean speed (m/s) | Near misses / min | Stalled | Median min TTC (s) |
|---|---|---|---|---|---|---|
| 11 | 30 | 0 | 19.52 | 0.02 | 0 | 11.8 |
| 22 | 30 | 2 (scenes 7023, 7025) | 19.56 | 0.05 | 0 | 9.5 |
| 33 | 30 | 3 (scenes 7008, 7010, 7015) | 19.41 | 0.05 | 0 | 12.5 |
| All | 90 | **5** | 19.49 | 0.04 | 0 | 11.3 |

| Pre-registered criterion | Result | Pass |
|---|---|---|
| 0 collisions | 5 of 90 runs (5.6%) | **No** |
| No stalled episode | 0 | Yes |
| Mean speed at least 17 m/s | 19.49 m/s | Yes |
| At most 0.1 near misses per minute | 0.04 | Yes |

**V21 does not meet the pre-registered acceptance criteria**, because of the collision criterion.

All five collisions have the same cause. The ego holds 20 m/s and keeps choosing
IDLE ("keep lane") while it slowly closes on a slower vehicle ahead. Closing speed
is 0.1-1.7 m/s, so the gap shrinks over 5-6 s, with TTC falling below 3 s and then
to zero. It never chooses SLOWER and never changes lane. This is the
creep-without-braking weakness first seen in V20. Stable PPO (V21) reduced it in
earlier evaluations, but it did not remove it. Traces are in
`results/final_validation_v21/traces/normal/`.

### Scripted stress cases, 60 s, scenes 7100-7119 (all three seeds)

| Case | Episodes | Event fired | Collisions (all after the event) | Mean speed (m/s) |
|---|---|---|---|---|
| Sudden braking ahead | 60 | 29 | 21 (72% of fired) | 17.7 |
| Aggressive cut-in | 60 | 21 | 5 (24% of fired) | 18.2 |
| Stopped vehicle in lane | 60 | 60 | 31 (52%) | 15.3 |
| Traffic slowdown | 60 | 60 | 0 | 15.3 |

Sudden braking and cut-in fire only when a vehicle is in the trigger window
(15-50 m ahead, or 8-25 m ahead in the next lane) between 8 s and 40 s. In the
other episodes the 60 s run is ordinary traffic, and none of those crashed.

The stress cases show the same weakness more strongly. The model handles gradual
slowdowns (0 collisions), but it often fails to brake for a sharply slower or
stopped vehicle in its lane. That fits the normal-traffic failures and the 3D
showcase, where adding a time-to-collision rule (brake when TTC < 3 s) prevented
every such collision in the runs shown in the README.
