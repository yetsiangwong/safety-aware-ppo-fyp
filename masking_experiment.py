"""Independent V12-reward action-mask experiment. See MASKING_EXPERIMENT.md."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from math import isfinite
from pathlib import Path
from statistics import mean
from uuid import uuid4

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from safety_aware_driving.config import load_config
from safety_aware_driving.envs import make_environment
from safety_aware_driving.evaluate import evaluate_model
from safety_aware_driving.masking import LABELS, MASK_RULE, PhysicalLaneMask
from safety_aware_driving.train import RewardDiagnosticsCallback

ROOT = Path(__file__).resolve().parent
SCENES = list(range(200, 205)) + list(range(400, 420))
POLICY_SEEDS = [501, 502, 503, 504, 505]
SOURCE = ROOT/'artifacts/models_v12_pilot/safety/seed_22'
MASKED = ROOT/'artifacts/models_v13_masking'
CONTROL = ROOT/'artifacts/models_v12_control'
# Training reward only. Evaluation always uses the same safety monitor/metrics.
VARIANT = 'safety'


def cuda_required():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback')


def versions():
    return {p: importlib.metadata.version(p) for p in ('stable-baselines3', 'sb3-contrib', 'torch', 'highway-env', 'gymnasium')}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    # Finite metrics in the summaries; per-episode legacy TTC means may be NaN.
    def clean(v):
        if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)): return [clean(x) for x in v]
        if isinstance(v, float) and not isfinite(v): return None
        return v
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(clean(data), indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def model_folder(mode, seed, override=None):
    if override:
        return override.resolve()/'safety'/f'seed_{seed}'
    if mode == 'trained':
        return MASKED/VARIANT/f'seed_{seed}'
    old = ROOT/'artifacts/models_v12_pilot/safety'/f'seed_{seed}'
    return old if (old/'model.zip').is_file() else CONTROL/'safety'/f'seed_{seed}'


def load_checked(folder, mode):
    from sb3_contrib import MaskablePPO
    config = folder/'training_config.json'
    if json.loads(config.read_text()) != json.loads((SOURCE/'training_config.json').read_text()):
        raise ValueError(f'Config differs from frozen V12 reference: {config}')
    cls = MaskablePPO if mode == 'trained' else PPO
    if mode == 'trained':
        meta = json.loads((folder/'masking_metadata.json').read_text())
        if meta['mask_rule'] != MASK_RULE or meta['condition'] != 'trained':
            raise ValueError('Mask checkpoint provenance mismatch')
    model = cls.load(folder/'model.zip', device='cuda:0')
    if model.device.type != 'cuda': raise RuntimeError('Model not on CUDA')
    return model


def summarize(rows, expected):
    metrics = ['collision', 'near_miss_events', 'average_speed_mps', 'stopped_time_fraction',
               'mean_abs_jerk_mps3', 'lane_changes_per_minute', 'unsafe_lane_change_requests',
               'invalid_lane_change_fraction', 'reward_total_invalid_lane_change']
    # Never invent zero metrics for legacy/resumed rows that lack these fields.
    metrics += [name for name in ('lane_boundary_crossings', 'lateral_requests',
                'completed_lane_change_count', 'completed_lane_changes_per_minute',
                'target_lane_change_count', 'unfinished_target_change_count',
                'unfinished_reversal_count') if rows and all(name in r for r in rows)]
    groups = []
    keys = sorted({(r['condition'], r['training_seed'], r['policy_mode'], r['policy_seed']) for r in rows}, key=str)
    for condition, seed, policy_mode, policy_seed in keys:
        selected = [r for r in rows if (r['condition'], r['training_seed'], r['policy_mode'], r['policy_seed']) == (condition, seed, policy_mode, policy_seed)]
        groups.append({'condition': condition, 'training_seed': seed, 'policy_mode': policy_mode,
                       'policy_seed': policy_seed, 'episodes': len(selected),
                       'collisions': sum(int(r['collision']) for r in selected),
                       **{k: mean(float(r[k]) for r in selected) for k in metrics}})
    pooled = []
    for condition, seed in sorted({(r['condition'], r['training_seed']) for r in rows}):
        selected = [r for r in rows if r['condition'] == condition and r['training_seed'] == seed and r['policy_mode'] == 'stochastic']
        if selected:
            pooled.append({'condition': condition, 'training_seed': seed, 'episodes': len(selected),
                'policy_seeds': sorted({r['policy_seed'] for r in selected}),
                'collisions': sum(int(r['collision']) for r in selected),
                **{k: mean(float(r[k]) for r in selected) for k in metrics}})
    return {'completed_episodes': len(rows), 'expected_episodes': expected, 'runs': groups, 'stochastic_pooled': pooled,
            'note': 'Repeated development scenes, not independent new scenes. Report every stochastic repeat; never best-run selection. Zero invalid reward is expected under masking, not missing data.'}


def episode_key(row):
    return tuple(row[k] for k in ('condition', 'training_seed', 'policy_mode', 'policy_seed', 'evaluation_seed'))


def read_resume(out, manifest):
    saved = json.loads((out/'arguments.json').read_text(encoding='utf-8'))
    # Compare hashes, saved configs, versions and scene/sampling protocol before writes.
    if saved != json.loads(json.dumps(manifest)):
        raise ValueError('Resume parameters/models/versions differ from saved arguments; no results changed.')
    path = out/'episode_results.json'
    rows = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    expected = {(m['condition'], m['training_seed'], mode, seed, scene)
                for m in saved['models'] for mode, seed in saved['repeats'] for scene in saved['scenes']}
    done = set()
    for row in rows:
        key = episode_key(row)
        if key in done or key not in expected:
            raise ValueError('Duplicate or unexpected episode in saved results')
        if not isinstance(row.get('steps'), int) or row['steps'] <= 0:
            raise ValueError('Invalid saved episode step count')
        condition, train_seed, mode, seed, scene = key
        trace = out/'traces'/condition/f'seed_{train_seed}'/f'{mode}_{seed}'/f'safety_train_{train_seed}_eval_{scene}.csv'
        if not trace.is_file():
            raise FileNotFoundError(f'Completed episode trace is missing: {trace}')
        done.add(key)
    return rows, done


def evaluate(args):
    cuda_required()
    modes = [args.condition] if args.condition != 'all' else ['none', 'posthoc', 'trained']
    repeats = ([] if args.policy_mode == 'stochastic' else [('deterministic', None)])
    if args.policy_mode != 'deterministic': repeats += [('stochastic', s) for s in args.policy_seeds]
    jobs = [(m, s, model_folder(m, s, args.model_dir)) for m in modes for s in args.seeds]
    manifest = {'condition': args.condition, 'mask_rule': MASK_RULE,
        'seeds': args.seeds, 'scenes': SCENES, 'repeats': repeats, 'versions': versions(),
        'device': 'cuda:0', 'labels': LABELS,
        'sampling_seed_formula': '(policy_seed*1000003+scene) % (2**63-1)',
        'models': [{'condition':m, 'training_seed':s, 'path':str(f/'model.zip'),
                    'sha256':sha(f/'model.zip'), 'config':json.loads((f/'training_config.json').read_text())}
                   for m,s,f in jobs]}
    out = args.resume.resolve() if args.resume else ROOT/'results'/('masking_'+args.condition+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:6])
    rows, completed = read_resume(out, manifest) if args.resume else ([], set())
    # Preflight every input before creating or modifying an output directory.
    for mode, seed, folder in jobs:
        model = load_checked(folder, mode)
        if model.seed != seed: raise ValueError('Training seed does not match checkpoint')
        del model
    expected = len(jobs)*len(repeats)*len(SCENES)
    if args.check:
        print(f'Preflight passed: {len(rows)}/{expected} saved, {expected-len(rows)} remaining on CUDA; no outputs written.')
        return
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
        save_json(out/'arguments.json', manifest)
    else:
        print(f'Resuming: {len(rows)}/{expected} saved; skipping completed episodes.', flush=True)
        save_json(out/'summary.json', summarize(rows, expected))
    print(f'Output: {out}\nExpected episodes: {expected}', flush=True)
    for mode, seed, folder in jobs:
        if all((mode, seed, pm, ps, scene) in completed for pm, ps in repeats for scene in SCENES):
            continue
        model = load_checked(folder, mode)
        for policy_mode, policy_seed in repeats:
            for scene in SCENES:
                key = (mode, seed, policy_mode, policy_seed, scene)
                if key in completed:
                    continue
                print(f'[{len(rows)+1}/{expected}] {mode} train={seed} {policy_mode}/{policy_seed} scene={scene}', flush=True)
                trace_dir = out/'traces'/mode/f'seed_{seed}'/f'{policy_mode}_{policy_seed}'
                row = evaluate_model(folder/'model.zip', folder/'training_config.json', 'safety', seed, [scene],
                                     trace_dir, deterministic=policy_mode == 'deterministic', policy_seed=policy_seed,
                                     device='cuda:0', mask_mode=mode, loaded_model=model)[0]
                row.update(condition=mode, experiment_label=LABELS[mode], policy_mode=policy_mode, policy_seed=policy_seed)
                rows.append(row)
                save_json(out/'episode_results.json', rows)
                completed.add(key)
                save_json(out/'summary.json', summarize(rows, expected))
        del model
    print(f'Evaluation completed: {len(rows)}/{expected}', flush=True)


def train(args):
    from sb3_contrib import MaskablePPO
    cuda_required()
    source_path = SOURCE/'training_config.json'
    config = load_config(source_path)
    modes = ['trained', 'none'] if args.condition == 'paired' else [args.condition]
    jobs = [(m, s, model_folder(m, s)) for m in modes for s in args.seeds]
    expected_steps = ((args.timesteps + config.ppo['n_steps'] - 1)//config.ppo['n_steps'])*config.ppo['n_steps']
    for mode, seed, folder in jobs:
        if (folder/'model.zip').exists():
            existing = load_checked(folder, mode)
            if existing.seed != seed or existing.num_timesteps != expected_steps:
                raise ValueError(f'Existing model budget/seed differs: {folder}')
            del existing
        elif folder.exists():
            raise FileExistsError(f'Incomplete training directory: {folder}. Inspect before resuming; not overwritten.')
    if args.check:
        print(f'Training preflight passed: seeds={args.seeds}, conditions={modes}, expected_steps={expected_steps}.')
        return
    for mode, seed, folder in jobs:
        if (folder/'model.zip').exists():
            print(f'Reusing verified completed control/model: {folder}', flush=True)
            continue
        folder.mkdir(parents=True, exist_ok=False)
        (folder/'training_config.json').write_text(source_path.read_text(), encoding='utf-8')
        meta = {'condition': mode, 'label': LABELS[mode], 'mask_rule': MASK_RULE if mode == 'trained' else None,
                'seed': seed, 'reward_variant': VARIANT, 'requested_timesteps': args.timesteps, 'device': 'cuda:0',
                'versions': versions(), 'status': 'RUNNING', 'source_config_sha256': sha(source_path)}
        save_json(folder/'masking_metadata.json', meta)
        def build():
            env = make_environment(config, VARIANT)
            if mode == 'trained': env = PhysicalLaneMask(env)
            return Monitor(env, filename=str(folder/'monitor.csv'))
        vec = DummyVecEnv([build])
        vec.seed(seed)
        try:
            cls = MaskablePPO if mode == 'trained' else PPO
            kwargs = dict(config.ppo)
            kwargs['device'] = 'cuda:0'
            model = cls('MlpPolicy', vec, seed=seed, verbose=1,
                        tensorboard_log=str(folder/'tensorboard'), **kwargs)
            checkpoint = CheckpointCallback(save_freq=max(args.timesteps//5, 1),
                save_path=str(folder/'checkpoints'), name_prefix=f'{mode}_{seed}')
            model.learn(total_timesteps=args.timesteps, callback=[checkpoint, RewardDiagnosticsCallback()], progress_bar=False)
            model.save(folder/'model.zip')
            meta.update(status='SUCCEEDED', actual_timesteps=model.num_timesteps, model_sha256=sha(folder/'model.zip'))
            save_json(folder/'masking_metadata.json', meta)
            print(f'Saved {LABELS[mode]}, seed {seed}: {folder}', flush=True)
        except BaseException as exc:
            meta.update(status='INTERRUPTED_OR_FAILED', error=repr(exc))
            save_json(folder/'masking_metadata.json', meta)
            raise
        finally:
            vec.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    ev = sub.add_parser('evaluate')
    ev.add_argument('--condition', choices=['none', 'posthoc', 'trained', 'all'], default='posthoc')
    ev.add_argument('--seeds', type=int, nargs='+', default=[22])
    ev.add_argument('--policy-mode', choices=['deterministic', 'stochastic', 'both'], default='both')
    ev.add_argument('--policy-seeds', type=int, nargs='+', default=POLICY_SEEDS)
    ev.add_argument('--model-dir', type=Path)
    ev.add_argument('--check', action='store_true')
    ev.add_argument('--resume', type=Path, help='Continue this result directory; completed episodes are skipped')
    tr = sub.add_parser('train')
    tr.add_argument('--condition', choices=['none', 'trained', 'paired'], default='paired')
    tr.add_argument('--seeds', type=int, nargs='+', default=[22, 11, 33])
    tr.add_argument('--timesteps', type=int, default=20000)
    tr.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds): parser.error('Duplicate training seeds')
    if args.command == 'train' and args.timesteps <= 0: parser.error('Timesteps must be positive')
    if args.command == 'evaluate' and len(set(args.policy_seeds)) != len(args.policy_seeds): parser.error('Duplicate policy seeds')
    (evaluate if args.command == 'evaluate' else train)(args)


if __name__ == '__main__':
    main()
