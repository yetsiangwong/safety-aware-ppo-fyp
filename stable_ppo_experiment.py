"""V21 PPO-stability experiment; unchanged V20 rewards/observations/actions."""
import masking_experiment as experiment
from v14_budget_experiment import parse_args
from risk_features_experiment import CoverageCallback


def main(argv=None):
    args = parse_args(argv)
    experiment.SOURCE = experiment.ROOT / 'configs/v21_stable_ppo'
    experiment.MASKED = experiment.ROOT / 'artifacts/models_v21_stable_ppo_100k'
    experiment.LABELS = dict(experiment.LABELS)
    experiment.LABELS['trained'] = 'V21 smaller PPO updates; V20 rewards; V19 observations; fresh 100k'
    experiment.RewardDiagnosticsCallback = CoverageCallback
    print('V21: PPO-stability experiment (lr 1e-4, n_steps 2048, batch 128, target_kl 0.02), '
          '112 observations, CUDA only. Fresh 100000 requested steps; V20 rewards unchanged.', flush=True)
    (experiment.train if args.command == 'train' else experiment.evaluate)(args)


if __name__ == '__main__':
    main()
