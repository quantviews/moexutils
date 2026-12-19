import hashlib
import json
from types import SimpleNamespace

import pytest

from deploy.topton import broker


def account(level, status=2):
    return SimpleNamespace(id='test', status=status, access_level=level)


@pytest.mark.parametrize('bad', [[], [account(3)], [account(0)], [account(1)],
                                 [account(2), account(1, 3)], [account(2), account(99)]])
def test_reject_unsafe_accounts(bad):
    with pytest.raises(broker.Refused):
        broker.allowed(bad)


def test_no_save_until_verified(tmp_path, monkeypatch):
    key = tmp_path/'key'
    monkeypatch.setattr(broker, 'KEY', key)
    monkeypatch.setattr(broker.sys, 'stdin', SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(broker.getpass, 'getpass', lambda _: 'fake')
    monkeypatch.setattr(broker, 'rights', lambda _: broker.allowed([account(1)]))
    with pytest.raises(broker.Refused):
        broker.enroll()
    assert not key.exists()
    monkeypatch.setattr(broker, 'rights', lambda _: broker.allowed([account(2)]))
    broker.enroll()
    with pytest.raises(broker.Refused):
        broker.enroll()


def test_verify(tmp_path):
    expected = broker.allowed([account(2), account(3, 3)])
    script = tmp_path/'collector.py'
    script.write_bytes(b'test')
    dest = tmp_path/'portfolio/day'
    dest.mkdir(parents=True)
    raw = json.dumps(dict(errors=[], accounts=[dict(key=next(iter(expected)),
                                                    portfolio={'positions': []}, positions={'cash': []})])).encode()
    path = dest/'broker.json'
    path.write_bytes(raw)
    manifest = dict(broker_sha256=hashlib.sha256(raw).hexdigest(),
                    source_script_sha256=hashlib.sha256(script.read_bytes()).hexdigest())
    (dest/'manifest.json').write_text(json.dumps(manifest))
    assert broker.verify(tmp_path, script, expected) == manifest
    with pytest.raises(broker.Refused):
        broker.verify(tmp_path, script, {'unexpected'})
    path.write_bytes(raw+b' ')
    with pytest.raises(broker.Refused):
        broker.verify(tmp_path, script, expected)
