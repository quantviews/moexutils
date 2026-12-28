from unittest.mock import Mock
import json
import sys
import pytest

from deploy.topton import prefect_proof as proof


def event(root):
    receipt = dict(sha256='a'*64, session='2026-01-12', shadow_only=True, projects=6,
                   snapshot='v1', received_at='2026-01-13T00:00:00Z')
    job = dict(receipts=[receipt], inputs=dict(snapshot='v1', sessions=[receipt['session']]), folder='sessions-12345678')
    (root/'delivered-shadow.json').write_text(json.dumps(job))
    return receipt


@pytest.mark.skipif(sys.platform == 'win32', reason='TOPTON uses flock')
def test_retry_and_duplicate(tmp_path):
    receipt = event(tmp_path)
    run = Mock(side_effect=[RuntimeError(), 'ok'])
    state = tmp_path/'proofs'
    with pytest.raises(RuntimeError):
        proof.consume(tmp_path, state, run)
    assert proof.consume(tmp_path, state, run) == 'verified'
    assert proof.consume(tmp_path, state, run) == 'already verified'
    assert run.call_count == 2
    run.assert_called_with(receipt['sha256'])


def test_partial_or_mismatched_event(tmp_path):
    event(tmp_path)
    with pytest.raises(ValueError, match='Changed event'):
        proof.check_release(tmp_path, 'b'*64)
    (tmp_path/'pending-shadow.json').touch()
    with pytest.raises(ValueError, match='Incomplete'):
        proof.gate(tmp_path)


def test_evidence(tmp_path, monkeypatch):
    receipt = event(tmp_path)
    day, digest = receipt['session'], receipt['sha256']
    folder = tmp_path/'sessions-12345678'/day
    folder.mkdir(parents=True)
    ref = 'result-'+digest+'.json'
    (folder/'latest.json').write_text(json.dumps(dict(result_ref=ref, generated_at='2026-01-12T00:00:00Z')))
    lake = dict(latest_quality=dict(status='issues'), datasets=[])
    market = dict(name='moex-data', last_available_period='2026-01-09', details=dict(lake=lake))
    (folder/ref).write_text(json.dumps(dict(records=[market], confidential='private')))
    target = tmp_path/'delivery-audits'/day/(digest+'.json')
    target.parent.mkdir(parents=True)
    audit = dict(session=day, receipt=receipt, snapshot='v1', expected_period='2026-01-09', production_approved=False, market_aligned=True,
                 market_period='2026-01-09', qc='issues', lagging=[])
    target.write_text(json.dumps(audit))
    monkeypatch.setattr(proof, 'verify', lambda *_: (day, digest, {'snapshot':'v1'}))
    report = proof.check_release(tmp_path, digest)
    assert report['market'] != day and report['review'] and 'private' not in str(report)
    target.write_text(json.dumps(dict(audit, production_approved=True)))
    with pytest.raises(ValueError, match='Unconfirmed'):
        proof.check_release(tmp_path, digest)
    for change in (dict(snapshot='v2'), dict(qc='ok'), dict(lagging=['stocks']),
                   dict(market_period='2026-01-08'), dict(market_aligned=False)):
        target.write_text(json.dumps(dict(audit, **change)))
        with pytest.raises(ValueError, match='Unconfirmed'):
            proof.check_release(tmp_path, digest)
