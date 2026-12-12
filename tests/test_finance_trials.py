import json
from types import SimpleNamespace

import pytest

pytest.importorskip('prefect')
from moexutils import finance_trials as trial


def test_dividends_normalize_line_endings_only(tmp_path, monkeypatch):
    source = tmp_path/'dividends'
    (source/'data/raw').mkdir(parents=True)
    (source/'metadata').mkdir()
    for name in ('adjust_splits.py', 'official_dividends.py'):
        (source/name).write_text('#')
    original = source/'data/EXAMPLE.csv'
    original.write_bytes(b'amount\r\n100\r\n')

    def fake(argv, cwd, **kwargs):
        (cwd/'data/EXAMPLE.csv').write_bytes(b'amount\n100\n')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(trial.subprocess, 'run', fake)
    trial.run_job('dividends-adjust', tmp_path, tmp_path, tmp_path/'first')
    result = json.loads((tmp_path/'first/result.json').read_bytes())
    assert result['formatting_only'] == 1
    assert result['hashes'] != result['original_hashes']
    original.write_bytes(b'amount\r\n101\r\n')
    with pytest.raises(RuntimeError, match='projection'):
        trial.run_job('dividends-adjust', tmp_path, tmp_path, tmp_path/'second')
    assert original.read_bytes() == b'amount\r\n101\r\n'


def test_no_arbitrary_jobs_or_overwrite(tmp_path):
    with pytest.raises(ValueError):
        trial.run_job('trade', tmp_path, tmp_path, tmp_path)
    with pytest.raises(FileExistsError):
        trial.run_job('portfolio-preview', tmp_path, tmp_path, tmp_path)
