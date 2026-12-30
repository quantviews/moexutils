import json
from datetime import datetime
from moexutils.control_center import MSK, paper_observation
from moexutils.delivery_events import markers, fingerprint


def test_v2_only(tmp_path, monkeypatch):
    def put(rel, **values):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(values))

    def observe(dates, hour=11):
        return paper_observation(tmp_path, set(dates), dates[-1], datetime(2027, 1, 5, hour, tzinfo=MSK))

    monkeypatch.setenv("FUTURES_ANALYTICS_ROOT", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    root = tmp_path / 'outputs/mxi-paper-v2'
    patterns = {root: markers()[root]}
    put("outputs/mxi-paper-v1/intents/2026-12-10.json", status="target_ready")
    assert fingerprint(patterns) is None
    d, a, b = '2026-12-30', '2027-01-04', '2027-01-05'
    assert observe([d])['status'] == 'unconfirmed'
    put('configs/mxi-paper-v2-start.json', after_session=d, unrecorded_sessions=['2026-12-29', d])
    assert observe([d])['status'] == 'pending_start'
    assert observe([d, a])['missing_session'] == a
    put(root/'start.json', first_session=a)
    f = fingerprint(patterns)
    put(root/'intents'/f'{a}.json', session=a, status='target_ready', orders_sent=False, private='hidden')
    assert f and fingerprint(patterns) != f
    assert observe([d, a])['session'] == a
    assert 'hidden' not in str(observe([d, a]))
    assert observe([d, a, b])['reason'] == 'missing_valuation'
    put(root/'days'/f'{a}.json', session=a)
    assert observe([d, a, b], 9)['status'] == 'pending'
    assert observe([d, a, b])['missing_session'] == b
    put(root/'intents'/f'{b}.json', session=b, status='target_ready', orders_sent=True)
    assert observe([d, a, b])['status'] == 'unconfirmed'
