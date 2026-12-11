"""Braking preference in the four V20 deterministic creep crashes, per checkpoint.

Replays each crash trace exactly (asserted), keeps observations from the start
of the final braking-deficit run, then reports every checkpoint's SLOWER
probability and argmax share there. Diagnostic only: fixed states visited by
V20, not an evaluation of each model's own trajectory. No training or edits.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO

from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.masking import PhysicalLaneMask

ROOT = Path(__file__).resolve().parent
TRACES = ROOT/'results/masking_trained_20261019T042555Z_820771/traces/trained/seed_22/deterministic_None'
SCENES = (204, 402, 407, 419)
MODELS = {'V19': 'artifacts/models_v19_longitudinal_100k',
          'V20': 'artifacts/models_v20_joint_response_100k',
          'V21': 'artifacts/models_v21_stable_ppo_100k'}
SLOWER = 4


def creep_states(scene):
    trace = pd.read_csv(TRACES/f'safety_train_22_eval_{scene}.csv')
    deficit = (trace['reward/braking_response_deficit'] < 0).to_numpy()
    start = len(trace) - 1
    while start > 0 and deficit[start-1]:
        start -= 1
    config = load_config(ROOT/'configs/v20_joint_response/training_config.json')
    env = PhysicalLaneMask(make_environment(config, 'safety'))
    try:
        observation, _ = env.reset(seed=scene)
        states = []
        for step, action in enumerate(trace.action):
            if step >= start:
                states.append((observation, env.action_masks()))
            observation, *_ = env.step(int(action))
            if abs(env.unwrapped.vehicle.speed - trace.speed_mps[step]) > 1e-6:
                raise RuntimeError(f'Replay diverged: scene {scene} step {step}')
        return states
    finally:
        env.close()


def slower_stats(model, states):
    probabilities = []
    for observation, mask in states:
        tensor, _ = model.policy.obs_to_tensor(observation)
        with torch.no_grad():
            dist = model.policy.get_distribution(tensor, action_masks=mask)
        probabilities.append(dist.distribution.probs[0].cpu().numpy())
    p = np.asarray(probabilities)
    return float(p[:, SLOWER].mean()), float(np.mean(p.argmax(1) == SLOWER))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--versions', nargs='+', default=list(MODELS), choices=list(MODELS))
    args = parser.parse_args()
    states = {scene: creep_states(scene) for scene in SCENES}
    for version in args.versions:
        folder = ROOT/MODELS[version]/'safety/seed_22'
        files = sorted((folder/'checkpoints').glob('*_steps.zip'),
                       key=lambda f: int(f.stem.split('_')[-2])) + [folder/'model.zip']
        for path in files:
            if not path.is_file():
                continue
            model = MaskablePPO.load(path, device='cpu')
            cells = [f'{scene}: P={p:.2f} argmax={a:4.0%}' for scene, (p, a) in
                     ((s, slower_stats(model, states[s])) for s in SCENES)]
            print(f'{version} {path.stem:26s} ' + ' | '.join(cells), flush=True)


if __name__ == '__main__':
    main()
