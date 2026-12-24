import hashlib
import json

import pytest

from deploy.topton import check_shadow_cycles as cycles


@pytest.fixture
def night(tmp_path, monkeypatch):
    day, period = '2026-12-22', '2026-12-21'
    ops = tmp_path/'ops'
    run = ops/'refresh.test'
    run.mkdir(parents=True)
    audits = tmp_path/'transition'/'delivery-audits'/day
    audits.mkdir(parents=True)
    (run/'completed').touch()
    (run/'update.log').write_text('Bond sizes: 5 confirmed, 0 unresolved\nOptions registry: saved')
    (ops/'backup.ndjson').write_text('{"snapshot_id":"abc"}')
    (ops/'published.json').write_text(json.dumps(dict(version=42, snapshot='abc', fingerprint='x',
                                                      verified_at=day+'T05:00:00+03:00')))
    receipt = tmp_path/'receipt.json'
    receipt.write_text(json.dumps(dict(files={'ops/refresh.test/completed': hashlib.sha256(b'').hexdigest()})))
    monkeypatch.setattr(cycles.subprocess, 'check_output', lambda *a, **k: '{"MESSAGE":"Finished backup"}')
    digest = hashlib.sha256(b'accepted').hexdigest()
    audit = dict(snapshot=42, backup='abc', session=day, components=list(range(6)),
                 market_aligned=True, market_period=period, production_approved=False,
                 receipt=dict(session=day, snapshot=42, shadow_only=True, projects=6, sha256=digest,
                              received_at=day+'T06:00:00+03:00'))
    (audits/(digest+'.json')).write_text(json.dumps(audit))
    delivery = dict(folder='sessions-abcdefgh', inputs=dict(sessions=[day], snapshot=42, backup='abc'),
                    receipts=[audit['receipt']], delivered_at=day+'T06:00:01+03:00')
    (audits.parent.parent/'delivered-shadow.json').write_text(json.dumps(delivery))
    folder = audits.parent.parent/delivery['folder']/day
    folder.mkdir(parents=True)
    name = 'result-'+digest+'.json'
    (folder/name).write_bytes(b'accepted')
    (folder/'latest.json').write_text(json.dumps(dict(sha256=digest, result_ref=name)))
    return day, period, ops, run, receipt, audits, audit, delivery, folder


def test_requires_matching_night_receipt_and_clean_quality(tmp_path, night):
    day, period, ops, run, receipt, *_ = night
    for issues in (0, 9):
        data = dict(snapshot=42, verified_at=day+'T04:30:00+03:00', fingerprint='x',
                    periods=dict.fromkeys('abcd', period), status='issues' if issues else 'ok', issues=issues)
        for path in (ops/'refresh.json', run/'verified.json'):
            path.write_text(json.dumps(data))
        assert cycles.check(tmp_path, day, period, receipt)['accepted'] == (issues == 0)
    (tmp_path/'transition'/'pending-shadow.json').touch()
    gates = cycles.check(tmp_path, day, '2026-12-20', receipt)['gates']
    assert not gates['periods'] and not gates['delivery'] and not gates['clear']


@pytest.mark.parametrize('fault', ['none', 'missing', 'duplicate', 'wrong_period', 'changed_content',
                                   'foreign_receipt', 'wrong_pointer', 'missing_delivery'])
def test_multiple_editions_are_distinct_but_only_accepted_one_counts(tmp_path, night, fault):
    day, period, ops, run, receipt, audits, audit, delivery, folder = night
    data = dict(snapshot=42, verified_at=day+'T04:30:00+03:00', fingerprint='x',
                periods=dict.fromkeys('abcd', period), status='ok', issues=0)
    for path in (ops/'refresh.json', run/'verified.json'):
        path.write_text(json.dumps(data))
    digest = audit['receipt']['sha256']
    selected = audits/(digest+'.json')
    for aligned, other in [(False, 'a'*64), (True, 'f'*64)]:
        # Even a later, aligned audit must not replace the pinned receipt.
        r = dict(audit['receipt'], sha256=other, received_at=day+'T07:00:00+03:00')
        (audits/(other+'.json')).write_text(json.dumps(dict(audit, market_aligned=aligned, receipt=r)))
    if fault == 'missing':
        selected.rename(audits/'original.saved')
    elif fault == 'duplicate':
        (audits/'copy.json').write_bytes(selected.read_bytes())
    elif fault == 'wrong_period':
        selected.write_text(json.dumps(dict(audit, market_period='2026-12-20')))
    elif fault == 'changed_content':
        (folder/('result-'+digest+'.json')).write_bytes(b'changed')
    elif fault == 'foreign_receipt':
        delivery['receipts'] = [r]
        (tmp_path/'transition/delivered-shadow.json').write_text(json.dumps(delivery))
    elif fault == 'wrong_pointer':
        (folder/'latest.json').write_text(json.dumps(dict(sha256='f'*64, result_ref='result-'+digest+'.json')))
    elif fault == 'missing_delivery':
        (tmp_path/'transition/delivered-shadow.json').rename(tmp_path/'saved')
    result = cycles.check(tmp_path, day, period, receipt)
    assert result['gates']['delivery'] == result['accepted'] == (fault == 'none')
    if fault == 'none':
        assert result['delivery_sha256'] == digest
        assert set(result['receipts']) == {digest, 'a'*64, 'f'*64}
