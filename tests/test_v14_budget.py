import pytest
from v14_budget_experiment import parse_args, SHORT, LONG


def test_default_single_seed_fixed_budget():
    args = parse_args(['train'])
    assert args.seeds == [22]
    assert args.timesteps == 100000
    assert args.condition == 'trained'
    assert args.model_dir is None
    assert not SHORT.is_relative_to(LONG)
    assert not LONG.is_relative_to(SHORT)


def test_evaluation_protocol():
    args = parse_args(['evaluate', '--resume', 'results/example'])
    assert args.policy_mode == 'both'
    assert args.policy_seeds == [501, 502, 503, 504, 505]
    assert str(args.resume).endswith('example')


@pytest.mark.parametrize('argv', [
    ['train','--resume','results/example'], ['train','--seeds','22','22'],
    ['train','--timesteps','20000'],
])
def test_reject_ambiguous_budget_or_resume(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)
