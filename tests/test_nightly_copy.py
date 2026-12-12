from pathlib import Path

import duckdb
import pytest

from moexutils import nightly_copy, nightly_trial


def test_never_copy_into_production(tmp_path, monkeypatch):
    monkeypatch.setattr(nightly_copy.lake, 'DATA_ROOT', str(tmp_path))
    with pytest.raises(ValueError):
        nightly_copy.clone(tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


def test_catalog_location_guard_before_subprocess(tmp_path, monkeypatch):
    data = tmp_path/'data'
    for folder in (data/'lake', tmp_path/'dividends/data', tmp_path/'moexutils'):
        folder.mkdir(parents=True)
    (tmp_path/'copy.json').write_text('{}')
    (tmp_path/'moexutils/update_data.py').write_text('#')
    with duckdb.connect(str(data/'catalog.ducklake')) as db:
        db.execute('create table ducklake_metadata(key varchar, value varchar)')
        db.execute("insert into ducklake_metadata values ('data_path', ?)", [str(Path(tmp_path)/'elsewhere')])
    monkeypatch.setattr(nightly_trial.subprocess, 'run', lambda *a, **k: pytest.fail('must not launch'))
    with pytest.raises(ValueError, match='outside'):
        nightly_trial.run(tmp_path)
