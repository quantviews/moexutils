"""Audit recorded decisions without running strategies. Produce only isolated owner feeds."""
import argparse
from datetime import datetime, time, timedelta, timezone
import json
import os
from pathlib import Path
import re
import tempfile

import polars as pl

if __package__:
    from .private_inputs import FILES, ROOT
    from .shadow_chain import read, require, sha
else:
    from private_inputs import FILES, ROOT
    from shadow_chain import read, require, sha

MSK = timezone(timedelta(hours=3))


def reference_notice(record, reference):
    if not reference or record['name'] not in ('moexutils', 'moex-data', 'moex-analytics'):
        return
    record['details']['reference_data'] = reference
    record['errors'].append('refdata_stale')
    record['state'] = 'degraded'


def validate_private(root):
    require(root.resolve() == root and root.stat().st_mode & 0o077 == 0, 'Unsafe private root')
    manifest = root/'manifest.json'
    require(sha(manifest) == root.name, 'Manifest changed')
    hashes = read(manifest)
    require(set(hashes) == set(FILES), 'Unexpected private files')
    for name in FILES:
        path = root/name
        require(path.resolve() == path and path.stat().st_mode & 0o077 == 0
                and sha(path) == hashes[name], 'Private input mismatch')


def decision_at(data, journal, day):
    cutoff = datetime.combine(day, time(10), tzinfo=MSK)
    session = day.isoformat()
    folder = data/'observations/mxi-20261024/deliveries'/session
    path = journal/'decisions'/f'{session}.json'
    decision = read(path)
    events = [read(f) for f in (journal/'events').glob('*.json')]
    accepted = [e for e in events if e['status'] == 'signal_recorded'
                and e.get('decision', '').replace(chr(92), '/').split('/')[-1] == path.name]
    require(len(accepted) == 1 and accepted[0]['decision_sha256'] == sha(path)
            and accepted[0]['orders_sent'] is False and decision['orders_sent'] is False,
            'Missing or duplicate decision, changed bytes or order')
    pointer = folder/'pointer.json'
    meta, status = read(pointer), read(folder/'status.json')
    require(sha(pointer) == decision['input_pointer_sha256'] and meta == decision['input_metadata']
            and meta['session_date'] == decision['session_date'] == session == status['session_date']
            and status['published_ready'] is True and meta['calendar_complete_through'] >= session,
            'Unverified delivery')
    require(datetime.fromisoformat(decision['cutoff']) == cutoff
            and datetime.fromisoformat(meta['available_at']) <= cutoff
            and datetime.fromisoformat(decision['recorded_at']) >= cutoff, 'Wrong timing')
    frames = {}
    for key in ('positions', 'tradable', 'calendar'):
        artifact = folder/f'{key}.parquet'
        require(sha(artifact) == meta[key]['sha256'] == decision['source_files'][key]['sha256']
                and datetime.fromisoformat(meta[key]['available_at']) <= cutoff, 'Late or damaged input')
        frames[key] = pl.read_parquet(artifact)
    calendar = frames['calendar']['date'].to_list()
    require(calendar == sorted(set(calendar)) and day in calendar
            and frames['tradable'].select('date', 'tradable').rows() == [(day, True)], 'Invalid session')
    pos = frames['positions']
    require(pos.height and pos.null_count().sum_horizontal().item() == 0 and set(pos['asset']) == {'MXI'}
            and set(pos['is_fiz']) == {0, 1} and pos['date'].max() < day
            and pos.unique(['date', 'is_fiz']).height == pos.height
            and pos.group_by('date').len()['len'].min() == 2, 'Incomplete or duplicate positions')
    return dict(session=session, cutoff=cutoff.isoformat(), available_at=meta['available_at'],
                recorded_at=decision['recorded_at'], decision=sha(path), pointer=sha(pointer),
                rows=pos.height, last_positions=str(pos['date'].max()), orders_sent=False)


def session_audit(con, data, journal, day):
    record = decision_at(data, journal, day)
    sid = con.execute("SELECT max(snapshot_id) FROM ducklake_snapshots('lake') "
                      "WHERE snapshot_time<=?::TIMESTAMPTZ", [record['cutoff']]).fetchone()[0]
    require(type(sid) is int, 'Missing snapshot')
    version = f' AT (VERSION => {sid})'
    start, end, status, issues = con.execute(
        'SELECT run_id,finished,status,issues FROM lake.update_runs'+version+' ORDER BY 1 DESC LIMIT 1').fetchone()
    require(start.date() == day and start <= end and end.time() < time(10), 'Missing nightly run')
    qc = con.execute('SELECT "check",count(*) FROM lake.quality_log'+version+
                     ' WHERE run_id=? GROUP BY 1 ORDER BY 1', [start]).fetchall()
    require(sum(n for _, n in qc) == issues, 'Quality count mismatch')
    market = {}
    for table in ('stocks_adjusted', 'bonds', 'futures'):
        last = con.execute('SELECT max(date) FROM lake.' + table + version).fetchone()[0]
        require(str(last) == record['last_positions'], 'Unaligned period')
        market[table] = str(last)
    return dict(record, snapshot=sid, nightly_status=status, qc=dict(qc), market=market)


def native_period(base, today, *, observed_at=None):
    """Previous RFUD trade date, using only a calendar available at observation."""
    from moexutils.mxi_extension import FIRST, LAST, calendar

    cutoff = observed_at or datetime.now(MSK)
    require(cutoff.tzinfo is not None, 'Missing observation timezone')
    deliveries = base/'observations/mxi-20261024/deliveries'
    anchor = today
    if not (deliveries/str(today)/'pointer.json').is_file():
        # No independent close on additional sessions. Never walk past a missing
        # regular session or extrapolate beyond the reviewed exchange schedule.
        if not FIRST <= today <= LAST:
            return None
        anchor = calendar(today - timedelta(days=1))[-1]
        if anchor < FIRST or not (deliveries/str(anchor)/'pointer.json').is_file():
            return None
    root = deliveries/str(anchor)
    pointer = read(root/'pointer.json')
    status = read(root/'status.json')
    path = root/'calendar.parquet'
    require(pointer['session_date'] == status['session_date'] == str(anchor)
            and status['published_ready'] is True and pointer['calendar_complete_through'] >= str(anchor)
            and sha(path) == pointer['calendar']['sha256']
            and datetime.fromisoformat(pointer['calendar']['available_at']) <= cutoff
            and datetime.fromisoformat(pointer['available_at']) <= cutoff,
            'Invalid native calendar')
    dates = pl.read_parquet(path)['date'].to_list()
    require(dates == sorted(set(dates)) and len(dates) > 1 and dates[-1] == anchor,
            'Unknown previous session')
    return dates[-2] if anchor == today else anchor


def portfolio_dates(workspace, checked_at, verified_at):
    # The joint coverage date remains the oldest input. Publish dates only.
    def local(value):
        stamp = datetime.fromisoformat(value)
        if stamp.tzinfo is None or stamp > verified_at:
            raise ValueError('Unverified portfolio timestamp')
        return stamp.astimezone(MSK).date().isoformat()

    live = [local(item['as_of']) for item in workspace['positions']
            if item.get('broker') == 'tbank' and item.get('as_of')]
    manual = [local(item['as_of']) for item in workspace['statement_imports']]
    return dict(oldest=local(workspace['as_of_min']), newest=local(workspace['as_of_max']),
                broker_positions=min(live, default=None), statements=min(manual, default=None),
                telegram_checked=local(checked_at))


def portfolio_notes(dates):
    labels = {'broker_positions': 'Позиции Т-Банка', 'statements': 'Выписки',
              'telegram_checked': 'Проверка Telegram'}
    return [f"{label} — {dates[key] or 'нет подтверждения'}" for key, label in labels.items()]


def main():
    from moexutils import control_center as cc
    from moexutils.finance_trials import run_job
    parser = argparse.ArgumentParser()
    parser.add_argument('version')
    parser.add_argument('decision_day', type=datetime.fromisoformat)
    from shadow_time import annotate, market_source
    from mxi_landing import accepted, ROOT as landing
    args = parser.parse_args()
    require(re.fullmatch('[a-f0-9]{64}', args.version), 'Invalid private version')
    private = ROOT/args.version
    validate_private(private)
    root = Path.cwd()
    data = Path(os.environ['MOEX_DATA_ROOT']).resolve()
    require(data == Path('/data/moex/market/data') and os.environ['MOEX_NO_NOTIFY'] == '1'
            and os.environ['MOEX_PG_HOST'] == '/data/moex/market/socket', 'Outside shadow')
    finance = root/'finance'
    os.environ['MOEX_PORTFOLIO_ROOT'] = str(private/'portfolio')
    work = Path(tempfile.mkdtemp(prefix='sessions-', dir=root.parent))
    run_job('portfolio-preview', finance, data, work/'preview')
    preview = read(work/'preview/result.json')
    day = args.decision_day.date()
    receipt = accepted(landing, day)
    selected = read(ROOT/'latest.json')
    require(selected['version'] == args.version, 'Private version changed')
    selected.update(completed_at=read(private/FILES[2])['completed_at'],
                    checked_at=read(private/FILES[3])['checked_at'],
                    newest=read(private/FILES[1])['as_of_max'])
    doc = cc.collect(root/'inventory', finance, private/'research', data, private/'portfolio',
                     mxi_archive=landing/str(day))
    ops = data.parents[1]/'ops'
    backup = read(ops/'published.json')
    now = datetime.now(MSK)
    refresh = read(ops/'refresh.json')
    period = market_source(refresh, backup, preview['snapshot'], now)
    expected = native_period(ops.parent/'mxi-native', now.date())
    for record in doc['records']:
        require(not any(e.startswith('source_unavailable') for e in record['errors']), 'Source missing')
        name = record['name']
        if name in ('moexutils', 'moex-data'):
            require(record['last_available_period'] == str(period), 'Wrong closing date')
            if expected != period:
                record['errors'].append('market_calendar_unconfirmed' if expected is None else 'market_period_mismatch')
                record['state'] = 'degraded'
            record['details']['shadow_backup'] = dict(version=backup['version'], verified_at=backup['verified_at'],
                                                      fingerprint=backup['fingerprint'])
        if name == 'futures-analytics':
            record['errors'].append('archived_decision_only')
            record['state'] = 'degraded'
        if name == 'vectorbt':
            from event_vector import release
            vector = release(preview['snapshot'], period, now)
            if vector:
                record.update(vector)
        if name == 'vectorbt' and record['last_available_period'] != str(period):
            record['errors'].append('revalidation_period_mismatch')
            record['state'] = 'degraded'
        if name == 'moex-analytics':
            if record['last_available_period'] != str(period):
                record['errors'].append('portfolio_period_mismatch')
                record['state'] = 'degraded'
            record['details'] = dict(preview_date=preview['market_date'], preview_snapshot=preview['snapshot'],
                                     preview_sent=False,
                                     source_dates=portfolio_dates(read(private/FILES[1]),
                                                                  selected['checked_at'], now))
            details = record['details']
            details['review_notes'] = portfolio_notes(details['source_dates'])
            record['artifacts'] = []
        if name == 'research-program-2027':
            rows = record['details']['publications']
            record['last_available_period'] = min(r['status_reviewed'] for r in rows)
            record['input_version'] = sha(private/FILES[4])
            record['details'] = dict(publication_count=len(rows))
            record['artifacts'] = []
        reference_notice(record, refresh.get('reference'))
    validate_private(private)
    require(receipt == accepted(landing, day), 'Archived decision changed')
    verified_at = cc.now()
    doc['generated_at'] = cc.now()
    release_day, sid = annotate(doc, selected, receipt, verified_at)
    cc.publish(doc, work/release_day)
    print(json.dumps(dict(folder=work.name, release_day=release_day, snapshot=sid)))


if __name__ == '__main__':
    main()
