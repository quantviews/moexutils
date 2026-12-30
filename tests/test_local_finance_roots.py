import json

import pytest

from moexutils.delivery_events import markers
from moexutils.soyo_worker import project_environment


def test_observer_uses_local_finance_inputs(tmp_path, monkeypatch):
    cfg = tmp_path / 'project-roots.json'
    assert project_environment(cfg) == {}
    finance = tmp_path / 'local'
    for name in ('moexutils', 'vectorbt', 'dividends'):
        (finance / name).mkdir(parents=True)
    futures = tmp_path / 'futures-analytics'
    previous = {'futures-analytics': str(futures)}
    cfg.write_text(json.dumps(previous))
    assert project_environment(cfg) == {'FUTURES_ANALYTICS_ROOT': str(futures)}
    cfg.write_text(json.dumps(dict(previous, finance=str(finance))))
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    for k, v in project_environment(cfg).items():
        monkeypatch.setenv(k, v)
    paths = markers()
    assert finance / 'vectorbt/outputs/snapshots' in paths
    assert finance / 'moexutils/logs' in paths
    assert futures / 'outputs/mxi-paper-v2' in paths


def test_invalid_or_cloud_root_is_never_used(tmp_path):
    cfg = tmp_path / 'project-roots.json'
    cloud = tmp_path / 'Yandex.Disk' / 'finance'
    for name in ('moexutils', 'vectorbt', 'dividends'):
        (cloud / name).mkdir(parents=True)
    for data in ([], {'other': str(tmp_path)}, {'finance': 'relative'}, {'finance': str(cloud)},
                 {'moex-analytics': str(tmp_path)}, {'finance': 5}):
        cfg.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            project_environment(cfg)
