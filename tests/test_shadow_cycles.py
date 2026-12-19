import hashlib
import json

from deploy.topton import check_shadow_cycles as cycles


def test_requires_matching_night_receipt_and_clean_quality(tmp_path, monkeypatch):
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
    audit = dict(snapshot=42, backup='abc', session=day, components=list(range(6)),
                 market_aligned=True, market_period=period, production_approved=False,
                 receipt=dict(session=day, snapshot=42, shadow_only=True, projects=6, sha256='digest',
                              received_at=day+'T06:00:00+03:00'))
    (audits/'digest.json').write_text(json.dumps(audit))
    for issues in (0, 9):
        data = dict(snapshot=42, verified_at=day+'T04:30:00+03:00', fingerprint='x',
                    periods=dict.fromkeys('abcd', period), status='issues' if issues else 'ok', issues=issues)
        for path in (ops/'refresh.json', run/'verified.json'):
            path.write_text(json.dumps(data))
        assert cycles.check(tmp_path, day, period, receipt)['accepted'] == (issues == 0)
    (tmp_path/'transition'/'pending-shadow.json').touch()
    gates = cycles.check(tmp_path, day, '2026-12-20', receipt)['gates']
    assert not gates['periods'] and not gates['delivery'] and not gates['clear']
