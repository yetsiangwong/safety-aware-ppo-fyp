# Upstream source provenance

The two research dependencies were cloned from their official GitHub repositories on 14 August 2026 and are stored unchanged under `vendor/`.

| Dependency | Official repository | Tested commit |
|---|---|---|
| HighwayEnv | https://github.com/Farama-Foundation/HighwayEnv | `07b824f9ba07074aa9591c53bd718ed1dba78514` |
| Stable-Baselines3 (PPO) | https://github.com/DLR-RM/stable-baselines3 | `06f613544574aa3157eba0ccee8570f5a8a8e1c9` |

The GitHub package retains the vendored source, license and attribution files; upstream Git metadata is not included. The project-level code imports these sources through editable installs in `requirements.txt`.

