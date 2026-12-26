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
    (run/'update.log').write_text('Bond sizes: 5 confirmed, 0 unresolved\nOptions registry: saved 2/2 series, 5 contract rows')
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
        result = cycles.check(tmp_path, day, period, receipt)
        assert result['technical_ok']
        assert result['accepted'] == (issues == 0)
    stale = cycles.check(tmp_path, '2026-12-23', period, receipt)
    assert stale['quality_status'] == 'no_current_release' and stale['snapshot_day'] == day
    for gate in ('periods', 'quality', 'registries', 'backup', 'delivery', 'refreshed'):
        assert not stale['gates'][gate]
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


@pytest.mark.parametrize('bad', ['none', 'log', 'audit', 'table', 'wrong_code', 'missing', 'history'])
def test_linked_recovery_not_a_timely_service(tmp_path, night, monkeypatch, bad):
    day, period, ops, run, receipt, *_ = night
    monkeypatch.setattr(cycles.subprocess, 'check_output', lambda *a, **k: '{"MESSAGE":"Failed to start"}')
    nested = run/'recheck'
    nested.mkdir()
    (nested/'completed').touch()
    log = (b'Bond sizes: 5 confirmed, 1 unresolved\nOptions registry: saved 2/2 series, 5 contract rows\n'
           b"[WARN] Bond size sources disagree for 1 bonds: ['XX0000000001']\n")
    (run/'update.log').write_bytes(log + (b'changed' if bad == 'log' else b''))
    recovery = dict(reason='bond_size', original_status='error', security='XX0000000001',
                    log_sha256=hashlib.sha256(log).hexdigest(), checked_at=day+'T09:00:00+03:00')
    if bad == 'wrong_code':
        recovery['security'] = 'XX0000000002'
    for version, path in [(40, run), (42, nested)]:
        tables = dict(quality_log=version, update_runs=version, market=version if bad == 'table' else 1)
        snapshots = [40] if version == 40 else ([42] if bad == 'history' else [40, 41, 42])
        raw = json.dumps(dict(version=version, findings=[['stock_stale', 'X']], snapshots=snapshots,
                              pins=[40], tables=tables)).encode()
        (path/'actual.json').write_bytes(raw)
        data = dict(snapshot=version, fingerprint=hashlib.sha256(raw).hexdigest(),
                    verified_at=day+'T09:01:00+03:00', periods=dict.fromkeys('abcd', period),
                    recovery=recovery if version == 40 else dict(recovery, previous_snapshot=40),
                    status='issues', issues=1)
        if not (bad == 'missing' and version == 40):
            (path/'verified.json').write_text(json.dumps(data))
    (ops/'refresh.json').write_text(json.dumps(data))
    (ops/'published.json').write_text(json.dumps(dict(version=42, snapshot='abc', fingerprint=data['fingerprint'],
                                                      verified_at=day+'T09:02:00+03:00')))
    if bad == 'audit':
        (nested/'actual.json').write_text('{}')
    result = cycles.check(tmp_path, day, period, receipt)
    assert result['recovery_verified'] == (bad == 'none')
    assert result['gates']['registries'] == (bad == 'none')
    assert not result['gates']['on_time'] and not result['gates']['service']
    assert not result['technical_ok'] and not result['accepted']


def test_manifest_and_registry_fail_closed(tmp_path):
    p = tmp_path/'manifest.json'
    p.write_text('{"files":{}}')
    assert not cycles.installation(tmp_path, p)
    p.write_text(json.dumps(dict(files={'absent': 'a'*64})))
    assert not cycles.installation(tmp_path, p)
    log = 'Bond sizes: 5 confirmed, 10 unresolved\nOptions registry: 0 pending / 100 relevant series'
    assert not cycles.registry_checks(log, False)
    assert cycles.registry_checks(log.replace('10 unresolved', '0 unresolved'), False)
    assert not cycles.registry_checks('Bond sizes: 0 confirmed, 0 unresolved\nOptions registry: saved 1/2 series, 8 contract rows', False)


def test_transport_does_not_clear_restricted_registry_or_quality(tmp_path, night):
    day, period, ops, run, receipt, audits, audit, *_ = night
    data = dict(snapshot=42, verified_at=day+'T04:30:00+03:00', fingerprint='x',
                periods=dict.fromkeys('abcd', period), status='issues', issues=1,
                reference=dict(status='stale', through='2026-12-18', required=period,
                               blocked=['bond_size_refresh']))
    for path in (ops/'refresh.json', run/'verified.json'):
        path.write_text(json.dumps(data))
    log = """[WARN] Reference Data 2026-12-21 offset=0 HTTP 200: subscription required
[SOURCE] Reference Data restricted; dated parameters and bond size refresh blocked
[refdata_stale] stock_refdata: delayed
Options registry: saved 2/2 series, 5 contract rows"""
    (run/'update.log').write_text(log)
    audit['market_aligned'] = False
    path = next(audits.glob('*.json'))
    path.write_text(json.dumps(audit))
    result = cycles.check(tmp_path, day, period, receipt)
    assert result['technical_ok'] and result['receipt_verified']
    assert result['blocked_registries'] == ['bond_sizes']
    assert not result['calendar_aligned'] and not result['accepted']
    for broken in (log+'\nBond sizes: 0 confirmed, 1 unresolved', log.replace('2/2','1/2'),
                   log+'\n[WARN] another problem', log.replace('subscription required','bad schema'),
                   log.replace('refdata_stale','other')):
        (run/'update.log').write_text(broken)
        assert not cycles.check(tmp_path, day, period, receipt)['technical_ok']
    (run/'update.log').write_text(log)
    audit['market_period'] = '2026-12-18'
    path.write_text(json.dumps(audit))
    assert not cycles.check(tmp_path, day, period, receipt)['technical_ok']
