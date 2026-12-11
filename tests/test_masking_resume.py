import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mask_resume', ROOT/'masking_experiment.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def saved(tmp_path):
    manifest = {'models':[{'condition':'none','training_seed':22,'sha256':'abc'}],
                'repeats':[('stochastic',501)],'scenes':[200,201]}
    row = dict(condition='none',training_seed=22,policy_mode='stochastic',policy_seed=501,evaluation_seed=200,steps=300)
    module.save_json(tmp_path/'arguments.json',manifest)
    module.save_json(tmp_path/'episode_results.json',[row])
    trace = tmp_path/'traces/none/seed_22/stochastic_501/safety_train_22_eval_200.csv'
    trace.parent.mkdir(parents=True)
    trace.touch()
    return tmp_path,manifest,row,trace


def test_resume_keeps_saved_rows(saved):
    out,manifest,row,_ = saved
    rows,done = module.read_resume(out,manifest)
    assert rows == [row]
    assert ('none',22,'stochastic',501,200) in done
    assert ('none',22,'stochastic',501,201) not in done


def test_changed_model_rejected_without_writes(saved):
    out,manifest,_,_ = saved
    original = (out/'episode_results.json').read_bytes()
    manifest['models'][0]['sha256'] = 'changed'
    with pytest.raises(ValueError,match='differ'):
        module.read_resume(out,manifest)
    assert (out/'episode_results.json').read_bytes() == original


def test_duplicate_rejected(saved):
    out,manifest,row,_ = saved
    module.save_json(out/'episode_results.json',[row,row])
    with pytest.raises(ValueError,match='Duplicate'):
        module.read_resume(out,manifest)


def test_missing_trace_rejected(saved):
    out,manifest,_,trace = saved
    trace.unlink()
    with pytest.raises(FileNotFoundError):
        module.read_resume(out,manifest)
