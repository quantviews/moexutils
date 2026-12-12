import pytest

pytest.importorskip('prefect')
from deploy.topton import trial
from deploy.topton.relocate_queue import OLD, validate_paths


def test_isolated_settings(monkeypatch):
    for key in ('MOEX_DATA_ROOT', 'MOEX_PG_HOST', 'MOEX_PG_DATABASE', 'MOEX_LAKE_CATALOG',
                'MOEX_BACKUP_DIR', 'PGHOST', 'PGPASSWORD', 'PYTHONPATH'):
        monkeypatch.setenv(key, 'production')
    env = trial.environment()
    assert env['MOEX_PG_DATABASE'] == 'moex_run36163'
    assert env['MOEX_PG_HOST'] == str(trial.BASE/'socket')
    assert env['MOEX_DATA_ROOT'] == str(trial.RUN/'data')
    assert env['MOEX_NO_NOTIFY'] == '1'
    for key in ('MOEX_LAKE_CATALOG', 'MOEX_BACKUP_DIR', 'PGHOST', 'PGPASSWORD', 'PYTHONPATH'):
        assert key not in env


def test_observation_time_cannot_mask_changed_data():
    base = dict(duckdb='1', tables={'bonds': [1, 2], 'futures': [1, 3], 'update_runs': [1, 3]},
                market={'futures': [1, 2]}, findings=[['x', 'abc']])
    newer = dict(base, tables={'bonds': [1, 4], 'futures': [1, 5], 'update_runs': [1, 6]})
    diff = trial.compare(base, newer)
    assert diff['unexplained'] == ['bonds']
    assert diff['observed_only'] == ['futures']
    newer.update(market={'futures': [1, 6]}, findings=[])
    diff = trial.compare(base, newer)
    assert diff['unexplained'] == ['bonds', 'futures']
    assert not diff['same_checks']
    with pytest.raises(ValueError):
        trial.compare(base, dict(newer, duckdb='2'))


def test_refuse_unverified_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, 'RUN', tmp_path)
    monkeypatch.setattr(trial, 'get_run_logger', lambda: None)
    with pytest.raises(RuntimeError, match='isolated'):
        trial.trial.fn()


def test_cleanup_paths_are_local_and_disjoint(tmp_path):
    root = tmp_path.resolve()
    file = root/'main/test.parquet'
    file.parent.mkdir()
    file.touch()
    queued = [OLD+'main/test.parquet']
    validate_paths(root, queued, set())
    with pytest.raises(ValueError):
        validate_paths(root, queued, {file})
    for name in ('main/../main/test.parquet', 'main/missing.parquet', 'main/other.sql', '/etc/test.parquet'):
        with pytest.raises(ValueError):
            validate_paths(root, [OLD+name], set())
    assert file.exists()
