"""V23 fair baseline: V21 in every respect except the training reward. See V23_EXPERIMENT.md.

The baseline trains on highway-env's default reward (variant 'baseline') with the
unchanged V21 config: same observations, physical lane mask, MaskablePPO
settings, 100k budget and training seeds. Both models are then measured with the
same safety monitor on the same scenes, so the difference isolates the
safety-aware reward engine.
"""
import argparse
import json
from math import comb
from pathlib import Path
from statistics import mean, median

import final_validation as validation
import masking_experiment as experiment
from risk_features_experiment import CoverageCallback

CONFIG_DIR = experiment.ROOT/'configs/v21_stable_ppo'
MODELS = experiment.ROOT/'artifacts/models_v23_fair_baseline_100k'
VALIDATION_OUT = experiment.ROOT/'results/final_validation_v23_baseline'
COMPARISON = experiment.ROOT/'results/fair_baseline_comparison_v21_v23.json'
V21_DEV = [experiment.ROOT/'results/masking_trained_20261019T111000Z_69798e',
           experiment.ROOT/'results/masking_trained_20261021T080624Z_35b168']
STEPS = 100000
LABEL = 'V23 fair baseline: default highway-env reward; V21 config, observations, mask, PPO; fresh 100k'


def configure():
    experiment.SOURCE = CONFIG_DIR
    experiment.MASKED = MODELS
    experiment.VARIANT = 'baseline'
    experiment.LABELS = dict(experiment.LABELS)
    experiment.LABELS['trained'] = LABEL
    experiment.RewardDiagnosticsCallback = CoverageCallback


def check_models(seeds):
    # Guards against evaluating a safety-reward model under the baseline label.
    n = json.loads((CONFIG_DIR/'training_config.json').read_text())['ppo']['n_steps']
    expected = ((STEPS+n-1)//n)*n
    for seed in seeds:
        folder = MODELS/'baseline'/f'seed_{seed}'
        meta = json.loads((folder/'masking_metadata.json').read_text())
        if (meta.get('reward_variant') != 'baseline' or meta['status'] != 'SUCCEEDED'
                or meta['actual_timesteps'] != expected
                or meta['model_sha256'] != experiment.sha(folder/'model.zip')):
            raise ValueError(f'Not a completed V23 baseline model: {folder}')


def exact_mcnemar(b, c):
    """Two-sided exact p-value from the discordant pairs of a paired comparison."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2*sum(comb(n, i) for i in range(min(b, c)+1))/2**n)


def paired(v21, v23, key):
    left = {key(r): bool(r['collision']) for r in v21}
    right = {key(r): bool(r['collision']) for r in v23}
    shared = sorted(set(left) & set(right), key=str)
    b = sum(right[k] and not left[k] for k in shared)
    c = sum(left[k] and not right[k] for k in shared)
    return {'pairs': len(shared), 'baseline_only_collisions': b, 'v21_only_collisions': c,
            'exact_mcnemar_p': exact_mcnemar(b, c)}


def validation_rows(folder):
    return [r for seed in validation.SEEDS if (folder/f'episodes_seed_{seed}.json').exists()
            for r in json.loads((folder/f'episodes_seed_{seed}.json').read_text())]


def case_summary(rows):
    fired = [r for r in rows if r['case_triggered']]
    return {'episodes': len(rows), 'event_fired': len(fired),
            'collisions': sum(r['collision'] for r in rows),
            'collisions_after_event': sum(r['collision'] and r['steps'] > r['case_trigger_step'] for r in fired),
            'near_misses_per_minute': mean(r['near_misses_per_minute'] for r in rows),
            'median_min_ttc_s': median(r['minimum_ttc_s'] for r in rows),
            'average_speed_mps': mean(r['average_speed_mps'] for r in rows),
            'stalled_episodes': sum(r['stopped_time_fraction'] > 0 for r in rows),
            'completed_lane_changes_per_minute': mean(r['completed_lane_changes_per_minute'] for r in rows),
            'mean_abs_jerk_mps3': mean(r['mean_abs_jerk_mps3'] for r in rows)}


def dev_rows(folders):
    rows = [r for folder in folders for r in json.loads((folder/'episode_results.json').read_text())]
    keys = [(r['training_seed'], r['policy_mode'], r['policy_seed'], r['evaluation_seed']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f'Overlapping episodes across development result folders: {folders}')
    return rows


def dev_summary(rows, mode):
    selected = [r for r in rows if r['policy_mode'] == mode]
    return {'episodes': len(selected), 'collisions': sum(int(r['collision']) for r in selected),
            'near_miss_events': mean(float(r['near_miss_events']) for r in selected),
            'average_speed_mps': mean(float(r['average_speed_mps']) for r in selected),
            'mean_abs_jerk_mps3': mean(float(r['mean_abs_jerk_mps3']) for r in selected),
            'lane_changes_per_minute': mean(float(r['lane_changes_per_minute']) for r in selected)}


def compare(args):
    result = {'note': 'Same config, observations, mask, PPO, budget, training seeds and scenes; only the training '
                      'reward differs. Paired by training seed and scene. Scripted cases are stress tests; whether an '
                      'event fires depends on the ego, so their pairs are indicative only.'}
    v21, v23 = validation_rows(validation.OUT), validation_rows(VALIDATION_OUT)
    if v21 and v23:
        result['final_validation'] = {}
        for case in validation.CASES:
            left = [r for r in v21 if r['case'] == case]
            right = [r for r in v23 if r['case'] == case]
            if left and right:
                result['final_validation'][case] = {
                    'v21': case_summary(left), 'v23_baseline': case_summary(right),
                    'paired_collisions': paired(left, right, lambda r: (r['training_seed'], r['evaluation_seed']))}
    if args.v23_dev:
        left, right = dev_rows(args.v21_dev), dev_rows([p.resolve() for p in args.v23_dev])
        key = lambda r: (r['training_seed'], r['policy_mode'], r['policy_seed'], r['evaluation_seed'])
        result['development'] = {mode: {'v21': dev_summary(left, mode), 'v23_baseline': dev_summary(right, mode),
                                        'paired_collisions': paired([r for r in left if r['policy_mode'] == mode],
                                                                    [r for r in right if r['policy_mode'] == mode], key)}
                                 for mode in ('deterministic', 'stochastic')}
    if len(result) == 1:
        raise FileNotFoundError('No V23 results yet: run validate and/or evaluate first.')
    experiment.save_json(COMPARISON, result)
    for part in ('final_validation', 'development'):
        for name, row in result.get(part, {}).items():
            p = row['paired_collisions']
            print(f"{part}/{name}: collisions V21={row['v21']['collisions']}/{row['v21']['episodes']} "
                  f"baseline={row['v23_baseline']['collisions']}/{row['v23_baseline']['episodes']}; "
                  f"speed V21={row['v21']['average_speed_mps']:.2f} baseline={row['v23_baseline']['average_speed_mps']:.2f}; "
                  f"discordant baseline-only={p['baseline_only_collisions']} V21-only={p['v21_only_collisions']} "
                  f"p={p['exact_mcnemar_p']:.3f}")
    print(f'Saved: {COMPARISON}')


def validate(args):
    # Same pre-registered protocol and unseen scenes as V21; the manifest
    # also requires the saved config to equal the V21 config.
    check_models(validation.SEEDS)
    validation.MODELS = MODELS/'baseline'
    validation.OUT = VALIDATION_OUT
    if args.summary:
        validation.summary(args)
    else:
        validation.run(argparse.Namespace(seeds=args.seeds, cases=list(validation.CASES)))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('train', 'evaluate'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--seeds', type=int, nargs='+', default=[22], choices=validation.SEEDS)
        cmd.add_argument('--check', action='store_true')
        if name == 'evaluate':
            cmd.add_argument('--policy-mode', choices=['deterministic', 'stochastic', 'both'], default='both')
            cmd.add_argument('--resume', type=Path, help='Continue this result directory')
    val = sub.add_parser('validate')
    val.add_argument('--seeds', type=int, nargs='+', default=validation.SEEDS, choices=validation.SEEDS)
    val.add_argument('--summary', action='store_true')
    cmp = sub.add_parser('compare')
    cmp.add_argument('--v23-dev', type=Path, nargs='+', help='V23 development evaluation result folders')
    cmp.add_argument('--v21-dev', type=Path, nargs='+', default=V21_DEV)
    args = parser.parse_args(argv)
    if len(set(getattr(args, 'seeds', []))) != len(getattr(args, 'seeds', [])):
        parser.error('Duplicate seeds')
    # Attributes masking_experiment.train/evaluate expect, fixed to the V21 protocol.
    args.condition = 'trained'
    args.timesteps = STEPS
    args.model_dir = None
    args.policy_seeds = list(experiment.POLICY_SEEDS)
    return args


def main(argv=None):
    args = parse_args(argv)
    configure()
    print('V23: fair baseline (default highway-env reward), unchanged V21 config, observations, mask and PPO; '
          'CUDA only. Fresh 100000 requested steps.', flush=True)
    if args.command == 'train':
        experiment.train(args)
    elif args.command == 'evaluate':
        check_models(args.seeds)
        experiment.evaluate(args)
    elif args.command == 'validate':
        validate(args)
    else:
        compare(args)


if __name__ == '__main__':
    main()
