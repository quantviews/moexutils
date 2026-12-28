from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip('prefect')
from moexutils import soyo_delivery as delivery  # noqa: E402


@pytest.mark.parametrize('age,disabled,reason', [(0, False, 'still enabled'), (61, True, 'Expired')])
def test_no_publish_after_rollback_or_backlog(monkeypatch, age, disabled, reason):
    run = SimpleNamespace(scheduled_start_time=datetime.now(timezone.utc) - timedelta(minutes=age))
    monkeypatch.setattr(delivery, 'flow_run', run)
    monkeypatch.setattr(delivery, 'legacy_disabled', lambda: disabled)
    command = Mock()
    monkeypatch.setattr(delivery.subprocess, 'run', command)
    with pytest.raises(RuntimeError, match=reason):
        delivery.deliver.fn()
    command.assert_not_called()


def test_transport_success_does_not_imply_acceptance(tmp_path, monkeypatch):
    monkeypatch.setattr(delivery, 'flow_run', SimpleNamespace(id='sample', scheduled_start_time=None))
    monkeypatch.setattr(delivery, 'legacy_disabled', lambda: True)
    monkeypatch.setattr(delivery, 'OUTPUT', tmp_path)
    receipt = tmp_path / 'prefect-acceptance.json'
    receipt.write_text('previous')
    sent = SimpleNamespace(returncode=0, stdout='{"sha256":"' + 'a'*64 + '","projects":6}')
    monkeypatch.setattr(delivery.subprocess, 'run', Mock(side_effect=[sent, TimeoutError()]))
    artifact = Mock()
    monkeypatch.setattr(delivery, 'create_table_artifact', artifact)
    with pytest.raises(TimeoutError):
        delivery.deliver.fn()
    artifact.assert_not_called()
    assert receipt.read_text() == 'previous'


@pytest.mark.parametrize('failed', [False, True])
def test_artifact_only_after_acceptance(tmp_path, monkeypatch, failed):
    monkeypatch.setattr(delivery, 'flow_run', SimpleNamespace(id='sample', scheduled_start_time=None))
    monkeypatch.setattr(delivery, 'legacy_disabled', lambda: True)
    monkeypatch.setattr(delivery, 'OUTPUT', tmp_path)
    digest = 'a'*64
    sent = SimpleNamespace(returncode=0, stdout='{"sha256":"' + digest + '","projects":6,"other":"private"}')
    calls = Mock(side_effect=[sent, None])
    artifact = Mock(side_effect=TimeoutError if failed else None)
    monkeypatch.setattr(delivery.subprocess, 'run', calls)
    monkeypatch.setattr(delivery, 'create_table_artifact', artifact)
    assert delivery.deliver.fn() == 6
    assert calls.call_count == 2
    artifact.assert_called_once_with(key='moex-delivery-v1', table=[
        dict(schema=1, scope='delivery', release=digest, projects=6)])
