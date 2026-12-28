from datetime import datetime
import hashlib
import json

import pytest

from deploy.topton import accept_shadow, direct_shadow, shadow_time as clock

NOW = '2026-03-05T07:11:00Z'
EARLY = '2026-03-05T09:30:00+03:00'
LATE = '2026-03-05T07:12:00Z'


def sample():
    rows = {name: dict(name=name, project_id=i, input_version='7', last_available_period='2026-03-04',
                       observed_at=NOW, details={}) for i, name in enumerate(sorted(clock.NAMES))}
    for name in ('moexutils', 'moex-data'):
        rows[name]['details']['lake'] = dict(snapshot_id=7, snapshot_at=EARLY, datasets=[],
                                             latest_quality=dict(checked_at=EARLY))
    rows['moex-analytics']['details'].update(preview_snapshot=7, preview_sent=False)
    rows['vectorbt']['details']['revalidation'] = dict(calculated_at=EARLY, input_version='7', data_end='2026-03-04')
    rows['futures-analytics']['details']['last_decision'] = dict(decision_sha256='abc')
    audit = dict(session='2026-03-04', last_positions='2026-03-03', orders_sent=False,
                 cutoff='2026-03-04T10:00:00+03:00', available_at='2026-03-04T06:30:00Z',
                 recorded_at='2026-03-04T07:00:01Z', decision='abc', pointer='7')
    private = dict(completed_at=EARLY, checked_at=EARLY, newest=EARLY, received_at=EARLY, verified_at=EARLY)
    doc = dict(records=list(rows.values()), audience='owner', source_id='financial_analytics', generated_at=NOW)
    clock.annotate(doc, private, dict(audit=audit, received_at=EARLY), NOW)
    return doc, rows


@pytest.mark.parametrize('name', sorted(clock.NAMES))
@pytest.mark.parametrize('bad', [LATE, '2026-03-05T06:30:00'])
def test_all_components_need_aware_available_versions(name, bad):
    doc, rows = sample()
    rows[name]['details']['availability']['verified_at'] = bad
    with pytest.raises(ValueError):
        clock.check(doc)


def test_one_current_feed_keeps_archived_session_separate():
    doc, rows = sample()
    raw = json.dumps(doc)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    pointer = dict(source_id=doc['source_id'], audience='owner', generated_at=NOW,
                   sha256=digest, result_ref=f'result-{digest}.json')
    day, _, audit = accept_shadow.verify(pointer, raw.encode())
    assert day == '2026-03-05' and audit['session'] == '2026-03-04'
    assert all(r['details']['availability']['historical_verified'] is False for r in rows.values())
    receipt = dict(session=day, snapshot=7, sha256=digest, projects=6, shadow_only=True)
    assert direct_shadow.receipts(json.dumps([pointer, raw]), json.dumps(receipt)) == [receipt]
    rows['futures-analytics']['details']['archived_session_audit']['received_at'] = LATE
    with pytest.raises(ValueError):
        clock.check(doc)


def test_calendar_triggers_one_recheck_and_audit_is_idempotent(tmp_path, monkeypatch):
    day = datetime.fromisoformat('2026-03-05').date()
    previous = datetime.fromisoformat('2026-03-04').date()
    monkeypatch.setattr(direct_shadow, 'BASE', tmp_path)
    monkeypatch.setattr(direct_shadow, 'native_period', lambda *args: None)
    assert direct_shadow.calendar_state(day) == {'calendar_pending': True}
    monkeypatch.setattr(direct_shadow, 'native_period', lambda *args: previous)
    assert direct_shadow.calendar_state(day) == {}
    doc, rows = sample()
    for name in ('moexutils', 'moex-data'):
        lake = rows[name]['details']['lake']
        lake['latest_quality']['status'] = 'issues'
        lake['datasets'] = [{'table': 'currency_fixings', 'last': '2026-03-03'}]
    for row in rows.values():
        row['state'] = 'degraded'
    folder = 'sessions-abcdefgh'
    path = tmp_path/folder/str(day)
    path.mkdir(parents=True)
    raw = json.dumps(doc).encode()
    digest = hashlib.sha256(raw).hexdigest()
    pointer = dict(source_id=doc['source_id'], audience='owner', generated_at=NOW,
                   sha256=digest, result_ref=f'result-{digest}.json')
    (path/pointer['result_ref']).write_bytes(raw)
    (path/'latest.json').write_text(json.dumps(pointer))
    receipt = dict(session=str(day), snapshot=7, sha256=digest, projects=6, shadow_only=True, received_at=NOW)
    job = dict(folder=folder, inputs=dict(sessions=[str(day)], snapshot=7, backup='b'), receipts=[receipt])
    summary = direct_shadow.audit_delivery(job)
    assert summary['market_aligned'] and summary['lagging'] == ['currency_fixings']
    assert not summary['production_approved']
    assert direct_shadow.audit_delivery(job) == summary
    assert len(list((tmp_path/'delivery-audits').glob('*/*.json'))) == 1
    receipt['sha256'] = 'bad'
    with pytest.raises(ValueError):
        direct_shadow.audit_delivery(job)


def test_emission_time_does_not_make_later_inputs_historical():
    doc, rows = sample()
    rows['vectorbt']['details']['revalidation']['calculated_at'] = LATE
    with pytest.raises(ValueError):
        clock.check(doc)


def test_require_matching_market_backup():
    refresh = dict(snapshot=7, verified_at=EARLY, fingerprint='a', status='issues',
                   periods=dict.fromkeys(('stocks_adjusted', 'indexes', 'bonds', 'futures'), '2026-03-04'))
    backup = dict(version=7, fingerprint='a', prepared_at=EARLY, verified_at=NOW)
    now = datetime.fromisoformat(NOW)
    assert str(clock.market_source(refresh, backup, 7, now)) == '2026-03-04'
    for diff in [dict(version=6), dict(fingerprint='b'), dict(verified_at=LATE)]:
        with pytest.raises(ValueError):
            clock.market_source(refresh, backup | diff, 7, now)


def test_shadow_inventory_is_pinned_and_does_not_replace_real_seed(tmp_path):
    release = tmp_path/'release'
    (release/'web').mkdir(parents=True)
    seed = release/'web/snapshot.json'
    inventory = tmp_path/'projects.json'
    inventory.write_text('[{"id": "test", "name": "project"}]')
    seed.write_text('{"sources":{"projects":{"state":"disconnected","rows":[]}}}')
    with pytest.raises(ValueError, match='version'):
        accept_shadow.adapter_release(release, tmp_path, inventory, '0'*64)
    copy = accept_shadow.adapter_release(release, tmp_path, inventory,
                                         hashlib.sha256(inventory.read_bytes()).hexdigest())
    assert json.loads(seed.read_bytes())['sources']['projects']['rows'] == []
    assert accept_shadow.adapter_release(copy, tmp_path, inventory, '0'*64) == copy


def test_offline_consumer_reuses_verified_single_release(tmp_path, monkeypatch, capsys):
    pytest.importorskip('fcntl')
    monkeypatch.setattr(accept_shadow.Path, 'home', lambda: tmp_path)
    release = tmp_path/'control-center/current'
    release.mkdir(parents=True)
    (release/'financial.py').write_text('# test adapter')
    (release/'web').mkdir()
    (release/'web/snapshot.json').write_text(json.dumps(
        dict(sources=dict(projects=dict(rows=[], state='disconnected')))))
    private = tmp_path/'control-center-shadow'
    private.mkdir()
    inventory = private/'projects.json'
    inventory.write_text('[{"id": "test", "name": "project"}]')
    doc, _ = sample()
    doc['infrastructure_version'] = hashlib.sha256(inventory.read_bytes()).hexdigest()
    raw = json.dumps(doc)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    pointer = dict(source_id=doc['source_id'], audience='owner', generated_at=NOW,
                   sha256=digest, result_ref=f'result-{digest}.json')
    calls = []

    def adapter(command, **kwargs):
        base = accept_shadow.Path(command[command.index('--base')+1])
        calls.append(base)
        (base/'state').mkdir()
        rows = [dict(id=i, version=digest) for i in range(6)]
        snapshot = dict(sources=dict(financial_analytics=dict(state='connected', rows=rows)))
        (base/'state/snapshot.json').write_text(json.dumps(snapshot))

    monkeypatch.setattr(accept_shadow.subprocess, 'run', adapter)
    for repeated in (False, True):
        accept_shadow.accept([json.dumps([pointer, raw])])
        assert json.loads(capsys.readouterr().out)['reused'] is repeated
    assert len(calls) == 1


@pytest.mark.parametrize("session,previous", [
    ("2026-12-26", "2026-12-25"), ("2026-12-27", "2026-12-25"),
    ("2026-12-28", "2026-12-25"), ("2027-01-03", "2026-12-30"),
    ("2027-01-08", "2027-01-06"), ("2027-01-09", "2027-01-08"),
])
def test_last_completed_session(tmp_path, session, previous):
    from datetime import date, timedelta
    import polars as pl
    from deploy.topton.session_shadow import native_period
    from moexutils.mxi_extension import calendar

    day, prior = map(date.fromisoformat, (session, previous))
    observed = datetime.fromisoformat(session+'T04:00:00+03:00')
    root = tmp_path/'observations/mxi-20261024/deliveries'
    def publish(d):
        target = root/str(d)
        target.mkdir(parents=True)
        path = target/'calendar.parquet'
        pl.DataFrame({'date': calendar(d)}).write_parquet(path)
        stamp = str(d)+'T09:30:00+03:00'
        meta = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), available_at=stamp)
        (target/'pointer.json').write_text(json.dumps(dict(session_date=str(d), available_at=stamp,
            calendar_complete_through=str(d), calendar=meta)))
        (target/'status.json').write_text(json.dumps(dict(session_date=str(d), published_ready=True)))
        return path
    publish(calendar(prior-timedelta(days=1))[-1])
    assert native_period(tmp_path, day, observed_at=observed) is None
    path = publish(prior)
    assert native_period(tmp_path, day, observed_at=observed) == prior
    with pytest.raises(ValueError):
        native_period(tmp_path, day, observed_at=datetime.fromisoformat(previous+'T09:00:00+03:00'))
    path.write_bytes(b'changed')
    with pytest.raises(ValueError):
        native_period(tmp_path, day, observed_at=observed)
    if day in calendar(day):
        publish(day)
        assert native_period(tmp_path, day, observed_at=observed+timedelta(hours=6)) == prior
