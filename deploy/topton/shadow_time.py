"""Availability evidence for a current diagnostic export. Never backdate a summary."""
from datetime import date, datetime, time, timedelta, timezone

MSK = timezone(timedelta(hours=3))
NAMES = {'moexutils', 'moex-data', 'vectorbt', 'futures-analytics', 'moex-analytics', 'research-program-2027'}


def instant(value):
    value = datetime.fromisoformat(value)
    if value.utcoffset() is None:
        raise ValueError('Missing timezone')
    return value.astimezone(MSK)


def check(doc):
    records = {r['name']: r for r in doc['records']}
    if len(doc['records']) != 6 or set(records) != NAMES:
        raise ValueError('Incomplete project set')
    created = instant(doc['generated_at'])
    market = records['moex-data']
    sid = market['details']['lake']['snapshot_id']
    if type(sid) is not int or records['moexutils']['details']['lake'] != market['details']['lake']:
        raise ValueError('Mixed market snapshots')
    for name, row in records.items():
        details = row['details']
        evidence = details['availability']
        if (not row['input_version'] or not row['last_available_period'] or not evidence['timestamps']
                or date.fromisoformat(row['last_available_period']) > created.date()
                or evidence['mode'] != 'current_diagnostic' or evidence['historical_verified'] is not False
                or not instant(row['observed_at']) <= instant(evidence['verified_at']) <= created
                or any(instant(t) > instant(evidence['verified_at']) for t in evidence['timestamps'].values())):
            raise ValueError('Future or unverified component')
        if name in ('moexutils', 'moex-data'):
            lake = details['lake']
            if (row['input_version'] != str(sid) or instant(lake['snapshot_at']) > created
                    or instant(lake['latest_quality']['checked_at']) > created
                    or any(d.get('last') and d['last'] > str(created.date()) for d in lake['datasets'])):
                raise ValueError('Inconsistent market time')
        if name == 'vectorbt' and (instant(details['revalidation']['calculated_at']) > created
                                   or details['revalidation']['input_version'] != row['input_version']
                                   or details['revalidation']['data_end'] != row['last_available_period']):
            raise ValueError('Future revalidation')
        if name == 'moex-analytics' and (details['preview_snapshot'] != sid or details['preview_sent'] is not False):
            raise ValueError('Stale preview')
    future = records['futures-analytics']
    audit = future['details']['archived_session_audit']
    cutoff = instant(audit['cutoff'])
    if (str(cutoff.date()) != audit['session'] or cutoff.time() != time(10)
            or audit['orders_sent'] is not False or audit['last_positions'] >= audit['session']
            or not instant(audit['available_at']) <= cutoff <= instant(audit['recorded_at'])
            <= instant(audit['received_at']) <= created
            or future['input_version'] != audit['pointer'] or future['last_available_period'] != audit['session']
            or future['details']['last_decision']['decision_sha256'] != audit['decision']):
        raise ValueError('Inconsistent archived observation')
    return str(created.date()), sid


def market_source(refresh, backup, sid, now):
    if (type(sid) is not int or refresh['snapshot'] != sid or int(backup['version']) != sid
            or refresh['fingerprint'] != backup.get('fingerprint')
            or refresh['status'] not in ('ok', 'issues')
            or not instant(refresh['verified_at']) <= instant(backup['prepared_at'])
            <= instant(backup['verified_at']) <= now):
        raise ValueError('Unverified market or mismatched backup')
    periods = refresh['periods']
    if set(periods) != {'stocks_adjusted', 'indexes', 'bonds', 'futures'} or len(set(periods.values())) != 1:
        raise ValueError('Missing or inconsistent closing periods')
    return date.fromisoformat(periods['indexes'])


def annotate(doc, private, receipt, verified_at):
    # Observed locally is an upper bound on receipt, never an exchange publication time.
    for row in doc['records']:
        name, d = row['name'], row['details']
        source = 'archived_revalidation'
        if name in ('moexutils', 'moex-data'):
            source = 'shadow_market'
            times = dict(snapshot_at=d['lake']['snapshot_at'], qc_at=d['lake']['latest_quality']['checked_at'])
        elif name == 'vectorbt':
            if d.get('report_sha256'):
                source = 'verified_event_revalidation'
            times = dict(calculated_at=d['revalidation']['calculated_at'])
        elif name == 'futures-analytics':
            source = 'archived_decision'
            times = dict(received_at=receipt['received_at'], recorded_at=receipt['audit']['recorded_at'],
                         source_available_at=receipt['audit']['available_at'])
            d['archived_session_audit'] = dict(receipt['audit'], received_at=receipt['received_at'])
        else:
            source = 'transferred_private'
            times = dict(received_at=private['received_at'], restored_at=private['verified_at'])
            if name == 'moex-analytics':
                times.update(completed_at=private['completed_at'], checked_at=private['checked_at'],
                             newest=private['newest'])
        d['availability'] = dict(mode='current_diagnostic', source=source,
                                 timestamps={k: instant(t).isoformat() for k, t in times.items()},
                                 verified_at=instant(verified_at).isoformat(),
                                 historical_verified=False)
        d['shadow_only'] = True
    return check(doc)
