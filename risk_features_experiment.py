"""V15 observation-only experiment with per-step training coverage counters."""
from pathlib import Path
import masking_experiment as experiment
from v14_budget_experiment import parse_args
from safety_aware_driving.train import RewardDiagnosticsCallback


class CoverageCallback(RewardDiagnosticsCallback):
    def __init__(self):
        super().__init__()
        self.counts = dict(steps=0, episodes=0, collision_episodes=0,
            closing_risk_steps=0, ttc_below_3_steps=0, gap_below_5_steps=0,
            risky_action_counts={str(i): 0 for i in range(5)})

    def _on_training_start(self):
        self.path = Path(self.model.tensorboard_log).parent/'training_coverage.json'
        self.flush()

    def flush(self):
        experiment.save_json(self.path, dict(self.counts,
            note='Pre-action step counts, not independent episodes. Closing risk: closing>0.5 and (TTC<5 or THW<1.5). Counts describe this training run, not exact evaluation-state coverage.'))

    def _on_step(self):
        super()._on_step()
        for info, done in zip(self.locals['infos'], self.locals['dones']):
            c = self.counts
            c['steps'] += 1
            c['episodes'] += int(done)
            c['collision_episodes'] += int(done and info.get('crashed', False))
            ttc = info['coverage/pre_ttc_s']
            thw = info['coverage/pre_thw_s']
            closing = info['coverage/pre_closing_mps']
            c['ttc_below_3_steps'] += int(ttc < 3)
            c['gap_below_5_steps'] += int(info['coverage/pre_gap_m'] < 5)
            if closing > 0.5 and (ttc < 5 or thw < 1.5):
                c['closing_risk_steps'] += 1
                c['risky_action_counts'][str(info['coverage/action'])] += 1
        if self.n_calls % 1024 == 0:
            self.flush()
        return True

    def _on_training_end(self):
        self.flush()


def main():
    args = parse_args()
    experiment.SOURCE = experiment.ROOT/'configs/v15_risk_features'
    experiment.MASKED = experiment.ROOT/'artifacts/models_v15_risk_features_100k'
    experiment.LABELS = dict(experiment.LABELS)
    experiment.LABELS['trained'] = 'V15 explicit risk observations; V14 rewards; fresh 100k'
    experiment.RewardDiagnosticsCallback = CoverageCallback
    (experiment.train if args.command == 'train' else experiment.evaluate)(args)


if __name__ == '__main__':
    main()
