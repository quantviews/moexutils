import hashlib
import json

import pytest

from moexutils import control_center_delivery as delivery


def test_corrupt_release_never_contacts_server(tmp_path, monkeypatch):
    raw = b'{}'
    digest = hashlib.sha256(raw).hexdigest()
    (tmp_path/f'result-{digest}.json').write_bytes(b'changed')
    (tmp_path/'latest.json').write_text(json.dumps({'sha256': digest, 'result_ref': f'result-{digest}.json'}))
    calls = []
    monkeypatch.setattr(delivery, 'run', lambda *a, **k: calls.append(a))
    with pytest.raises(ValueError, match='checksum'):
        delivery.deliver(tmp_path, 'soyo')
    assert not calls


def test_delivery_sends_only_release_and_frozen_pointer(tmp_path, monkeypatch):
    raw = b'{}'
    digest = hashlib.sha256(raw).hexdigest()
    name = f'result-{digest}.json'
    (tmp_path/name).write_bytes(raw)
    (tmp_path/'latest.json').write_text(json.dumps({'sha256': digest, 'result_ref': name}))
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if argv[0] == 'scp':
            from pathlib import Path
            assert json.loads(Path(argv[-2]).read_bytes())['sha256'] == digest
        return json.dumps({'state': 'connected', 'sha256': digest})

    monkeypatch.setattr(delivery, 'run', run)
    assert delivery.deliver(tmp_path, 'soyo')['state'] == 'connected'
    assert len(calls) == 3
    assert calls[1][-3] == str(tmp_path/name)
    assert '--only' in calls[-1][-1]
    assert 'financial_analytics' in calls[-1][-1]
