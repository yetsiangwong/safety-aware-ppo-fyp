"""V14 training-budget control: fresh 100k run, unchanged saved 20k config."""
import argparse
import json
from pathlib import Path

import masking_experiment as experiment

SHORT = experiment.ROOT / 'artifacts/models_v14_risk_response/safety/seed_22'
LONG = experiment.ROOT / 'artifacts/models_v14_risk_response_100k'
STEPS = 100000


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'evaluate'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[22])
    parser.add_argument('--policy-mode', choices=['deterministic', 'stochastic', 'both'], default='both')
    parser.add_argument('--resume', type=Path, help='Evaluation result directory only; not training recovery')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Duplicate seeds')
    if args.command == 'train' and args.resume:
        parser.error('--resume is evaluation-only; interrupted training must be inspected')
    args.condition = 'trained'
    args.timesteps = STEPS
    args.model_dir = None
    args.policy_seeds = list(experiment.POLICY_SEEDS)
    return args


def main(argv=None):
    args = parse_args(argv)
    # Use the exact configuration saved with the short-budget reference, not
    # a mutable experiment JSON. No reward/environment/PPO parameter changes.
    metadata = json.loads((SHORT/'masking_metadata.json').read_text())
    source_config = experiment.ROOT/'configs/v14_risk_response/training_config.json'
    if (metadata['status'] != 'SUCCEEDED'
            or metadata['model_sha256'] != experiment.sha(SHORT/'model.zip')
            or metadata['source_config_sha256'] != experiment.sha(source_config)
            or json.loads(source_config.read_text()) != json.loads((SHORT/'training_config.json').read_text())):
        raise ValueError('Short-budget reference integrity check failed')
    experiment.SOURCE = SHORT
    experiment.MASKED = LONG
    experiment.LABELS = dict(experiment.LABELS)
    experiment.LABELS['trained'] = 'V14 MaskablePPO, unchanged rewards, fresh 100k budget'
    if args.command == 'evaluate':
        config = json.loads((SHORT/'training_config.json').read_text())
        n = config['ppo']['n_steps']
        expected = ((STEPS+n-1)//n)*n
        for seed in args.seeds:
            folder = LONG/'safety'/f'seed_{seed}'
            meta = json.loads((folder/'masking_metadata.json').read_text())
            if (meta['status'] != 'SUCCEEDED' or meta['actual_timesteps'] != expected
                    or meta['model_sha256'] != experiment.sha(folder/'model.zip')):
                raise ValueError(f'Incomplete or mismatched 100k checkpoint: {folder}')
    print('V14 budget control: fresh 100000 requested steps (100352 actual); CUDA only.\n'
          f'Output models: {LONG}\nShort-budget reference is preserved.', flush=True)
    (experiment.train if args.command == 'train' else experiment.evaluate)(args)


if __name__ == '__main__':
    main()
