"""Final acceptance test of the V21 final models on unseen scenes. See FINAL_VALIDATION.md.

Protocol is fixed here before any held-out scene is run: final model.zip only
(no checkpoint selection), deterministic policy, scenes never used in any
earlier evaluation. Rerunning the same command resumes; finished episodes are
kept and never rerun.
"""
import argparse
import hashlib
import os
import json
from pathlib import Path
from statistics import mean, median

from safety_aware_driving.evaluate import evaluate_model
from safety_aware_driving.scenarios import CASES as ALL_CASES

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT/'configs/v21_stable_ppo/training_config.json'
MODELS = ROOT/'artifacts/models_v21_stable_ppo_100k/safety'
OUT = ROOT/'results/final_validation_v21'
SEEDS = [11, 22, 33]
# The pre-registered protocol: cases added later (the 'accident' presentation case) are not part of it.
CASES = {name: ALL_CASES[name] for name in ('normal', 'sudden_brake', 'cut_in', 'stopped_vehicle', 'traffic_slowdown')}
SCENES = {'normal': list(range(7000, 7030))}
SCENES.update({case: list(range(7100, 7120)) for case in CASES if case != 'normal'})
ACCEPTANCE = {'collisions': 0, 'stalled_episodes': 0, 'min_average_speed_mps': 17.0,
              'max_near_misses_per_minute': 0.1}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest():
    models = {}
    for seed in SEEDS:
        folder = MODELS/f'seed_{seed}'
        if json.loads((folder/'training_config.json').read_text()) != json.loads(CONFIG.read_text()):
            raise ValueError(f'Saved config differs from V21: {folder}')
        models[seed] = sha(folder/'model.zip')
    return {'models': models, 'scenes': SCENES, 'durations_s': {c: CASES[c].duration_s for c in CASES},
            'policy': 'deterministic', 'mask_mode': 'trained', 'acceptance_normal': ACCEPTANCE}


def save(path, data):
    # Per-process temp name: one window per seed runs at the same time.
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding='utf-8')
    tmp.replace(path)


def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    expected = json.loads(json.dumps(manifest()))
    path = OUT/'manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError('Models or protocol changed since this validation started; nothing run.')
    else:
        save(path, expected)
    from sb3_contrib import MaskablePPO
    for seed in args.seeds:
        folder = MODELS/f'seed_{seed}'
        model = MaskablePPO.load(folder/'model.zip', device='cuda:0')
        results = OUT/f'episodes_seed_{seed}.json'
        rows = json.loads(results.read_text()) if results.exists() else []
        done = {(r['case'], r['evaluation_seed']) for r in rows}
        for case in args.cases:
            for scene in SCENES[case]:
                if (case, scene) in done:
                    continue
                print(f'[seed {seed}] {case} scene {scene} ({CASES[case].duration_s}s)', flush=True)
                rows += evaluate_model(folder/'model.zip', folder/'training_config.json', 'safety', seed, [scene],
                                       OUT/'traces'/case/f'seed_{seed}', mask_mode='trained',
                                       loaded_model=model, case=case, duration_s=CASES[case].duration_s)
                save(results, rows)
    print('Finished requested episodes.', flush=True)


def summary(_):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for seed in SEEDS if (OUT/f'episodes_seed_{seed}.json').exists()
            for r in json.loads((OUT/f'episodes_seed_{seed}.json').read_text())]
    table = []
    for case in CASES:
        for seed in SEEDS + ['all']:
            group = [r for r in rows if r['case'] == case and seed in ('all', r['training_seed'])]
            if not group:
                continue
            fired = [r for r in group if r['case_triggered']]
            after = [r for r in fired if r['collision'] and r['steps'] > r['case_trigger_step']]
            table.append({
                'case': case, 'seed': seed, 'episodes': len(group),
                'expected': len(SCENES[case])*(len(SEEDS) if seed == 'all' else 1),
                'event_fired': len(fired), 'collisions': sum(r['collision'] for r in group),
                'collisions_after_event': len(after),
                'near_misses_per_minute': mean(r['near_misses_per_minute'] for r in group),
                'median_min_ttc_s': median(r['minimum_ttc_s'] for r in group),
                'average_speed_mps': mean(r['average_speed_mps'] for r in group),
                'stalled_episodes': sum(r['stopped_time_fraction'] > 0 for r in group),
                'completed_lane_changes_per_minute': mean(r['completed_lane_changes_per_minute'] for r in group),
                'mean_abs_jerk_mps3': mean(r['mean_abs_jerk_mps3'] for r in group),
            })
    normal = [r for r in rows if r['case'] == 'normal']
    checks = None
    if len(normal) == len(SCENES['normal'])*len(SEEDS):
        checks = {
            'collisions': sum(r['collision'] for r in normal) <= ACCEPTANCE['collisions'],
            'stalled_episodes': sum(r['stopped_time_fraction'] > 0 for r in normal) <= ACCEPTANCE['stalled_episodes'],
            'average_speed': mean(r['average_speed_mps'] for r in normal) >= ACCEPTANCE['min_average_speed_mps'],
            'near_misses': mean(r['near_misses_per_minute'] for r in normal) <= ACCEPTANCE['max_near_misses_per_minute'],
        }
    save(OUT/'summary.json', {'rows': table, 'normal_acceptance': checks,
                              'note': 'Deterministic final models on unseen scenes; scripted cases are stress tests.'})
    for row in table:
        print(' '.join(f'{k}={v:.2f}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()))
    print('Normal-traffic acceptance:', checks if checks else 'incomplete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    runner = sub.add_parser('run')
    runner.add_argument('--seeds', type=int, nargs='+', default=SEEDS, choices=SEEDS)
    runner.add_argument('--cases', nargs='+', default=list(CASES), choices=list(CASES))
    sub.add_parser('summary')
    args = parser.parse_args()
    run(args) if args.command == 'run' else summary(args)


if __name__ == '__main__':
    main()
