import json
from hashlib import sha256

import pytest

from deploy.topton import market_dag as dag


def test_shadow_gates(tmp_path, monkeypatch):
    monkeypatch.setattr(dag, 'OPS', tmp_path)
    session, period = '2026-03-03', '2026-03-02'
    ref = dict(snapshot=1, fingerprint='a'*64, issues=2, status='issues',
               periods=dict.fromkeys(('stocks_adjusted', 'indexes', 'bonds', 'futures'), period),
               verified_at=session+'T07:00:00+03:00')
    (tmp_path/'refresh.json').write_text(json.dumps(ref))
    with pytest.raises(ValueError):
        dag.market(session, session)
    (tmp_path/'refresh.pending').touch()
    with pytest.raises(ValueError):
        dag.market(period, session)
    (tmp_path/'refresh.pending').rename(tmp_path/'done')
    stamp = dag.market(period, session)
    assert stamp['review']
    doc = dict(version=1, fingerprint='a'*64, snapshot='b'*64, verified_at=session+'T07:05:00+03:00')
    for bad in [dict(version=2), dict(fingerprint='c'*64), dict(verified_at=session+'T06:00:00+03:00')]:
        (tmp_path/'published.json').write_text(json.dumps({**doc, **bad}))
        with pytest.raises(ValueError):
            dag.backup(stamp)
    (tmp_path/'published.json').write_text(json.dumps(doc))
    assert dag.backup(stamp)['backup'] == doc['snapshot']


def test_registry_rejects_different_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(dag, 'ROOT', tmp_path)
    root = tmp_path/'registry/catalogues'
    root.mkdir(parents=True)
    data = json.dumps({'vector_archive': 'c'*64}).encode()
    key = sha256(data).hexdigest()
    (root/(key+'.json')).write_bytes(data)
    monkeypatch.setattr(dag, 'launch', lambda _: key)
    with pytest.raises(ValueError):
        dag.registry(dict(archive='d'*64))
