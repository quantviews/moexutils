"""Read-only comparison of delivered owner feeds and versioned DuckLake inputs."""
import argparse
from datetime import date, datetime, time, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import duckdb
import polars as pl

from moexutils.control_center import MSK, PROJECTS, TABLES
from moexutils import lake

if __package__:
    from .session_shadow import decision_at, validate_private
else:
    from session_shadow import decision_at, validate_private

BASE = Path('/data/moex/transition')
SOURCES = (
    'nightly / QC / corporate actions', 'DuckLake / NAS', 'VectorBT revalidation',
    'MXI forward journal', 'portfolio workspace / broker', 'research registry',
)
LAGS = ('previous_session', 'previous_session', 'previous_session', 'session_10_MSK',
        'previous_session', '30_calendar_days')
ORIGINS = ('restored_lake', 'restored_lake', 'copied_manifest', 'archived_decision',
           'transferred_workspace', 'transferred_registry')


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def signature(value):
    return digest(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def stamp(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError('Missing timezone')
    return dt.astimezone(MSK)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def envelope(root, shadow):
    pointer = read(root/'latest.json')
    sha = pointer['sha256']
    require(re.fullmatch('[a-f0-9]{64}', sha) and pointer['result_ref'] == f'result-{sha}.json', 'bad pointer')
    raw = (root/pointer['result_ref']).read_bytes()
    doc = json.loads(raw)
    require(digest(raw) == sha and doc['generated_at'] == pointer['generated_at']
            and doc['audience'] == pointer['audience'] == 'owner'
            and doc['source_id'] == pointer['source_id'] == 'financial_analytics', 'bad release')
    records = {r['name']: r for r in doc['records']}
    require(len(doc['records']) == len({r['project_id'] for r in records.values()}) == 6
            and set(records) == set(PROJECTS)
            and all(r['details'].get('shadow_only', False) is shadow for r in records.values()), 'wrong projects')
    return sha, stamp(doc['generated_at']), records


def keyed(con, table, keys, sid, through=None):
    """Compare unordered sets of keys and key/value pairs including historical revisions."""
    require(type(sid) is int and keys and re.fullmatch('[a-zA-Z0-9_]+', table), 'unsafe table')
    source = f'lake."{table}" AT (VERSION => {sid})'
    schema = con.execute(f'DESCRIBE SELECT * FROM {source}').fetchall()
    cols = {r[0].lower(): r[0] for r in schema}
    names = ['"' + cols[k.lower()].replace('"', '""') + '"' for k in keys]
    dates = through is not None
    bucket = "strftime(date, '%Y-%m')" if dates else "'all'"
    where = 'WHERE date <= ?' if dates else ''
    nulls = ' OR '.join(k+' IS NULL' for k in names)
    sql = f"""
        WITH keyed_rows AS (
          SELECT {bucket} AS period, row({','.join(names)}) AS k,
                 ({nulls}) AS incomplete, hash(t) AS h
          FROM (SELECT * FROM {source} {where}) t
        ), grouped AS (
          SELECT period, k, incomplete, count(*) AS n, sum(h::HUGEINT) AS total, bit_xor(h) AS x
          FROM keyed_rows GROUP BY ALL
        )
        SELECT period, sum(n), count(*), sum(n-1), count(*) FILTER (WHERE incomplete),
               sum(hash(k)::HUGEINT), bit_xor(hash(k)), sum(total), bit_xor(x)
        FROM grouped GROUP BY period ORDER BY period
    """
    rows = con.execute(sql, [through] if dates else []).fetchall()
    return dict(schema=signature([r[:2] for r in schema]), keys=keys, rows=sum(r[1] for r in rows),
                duplicates=sum(r[3] for r in rows), null_keys=sum(r[4] for r in rows),
                periods={r[0]: [r[1], signature(r[2:7]), signature(r[7:])] for r in rows})


def fingerprints(sid, through, datasets):
    result = {}
    with tempfile.TemporaryDirectory() as tmp, lake.session(read_only=True, initialize_if_missing=False) as con:
        con.execute("SET TimeZone='Europe/Moscow'")
        con.execute('SET threads=3')
        con.execute("SET memory_limit='3GB'")
        con.execute("SET temp_directory=?", [tmp])
        for table in sorted(lake.tables(con)):
            keys = lake.TABLE_KEYS.get(table) or (['SECID'] if table.endswith('_securities') else None)
            if table == 'snapshot_pins':
                keys = ['snapshot_id']
            if not keys:
                result[table] = dict(error='key_unknown')
                continue
            try:
                result[table] = keyed(con, table, keys, sid, through if table in TABLES else None)
            except (duckdb.Error, KeyError) as exc:
                result[table] = dict(error=type(exc).__name__)
        for item in datasets:
            name = item['table']
            if name in TABLES and name in result and not result[name].get('error'):
                stats = con.execute(f'SELECT count(*), max(date) FROM lake."{name}" AT (VERSION => {sid})').fetchone()
                if stats[0] != item['rows'] or str(stats[1]) != item['last']:
                    result[name]['error'] = 'release_stats_mismatch'
    return result


def column_hashes(sid, through, names):
    results = {}
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        con.execute("SET TimeZone='Europe/Moscow'")
        con.execute('SET threads=3')
        for name in names:
            require(re.fullmatch('[a-zA-Z0-9_]+', name) and name in lake.tables(con), 'invalid table')
            keys = lake.TABLE_KEYS.get(name) or (['snapshot_id'] if name == 'snapshot_pins' else ['SECID'])
            source = f'lake."{name}" AT (VERSION => {int(sid)})'
            columns = [r[0] for r in con.execute(f'DESCRIBE SELECT * FROM {source}').fetchall()
                       if r[0].lower() not in {k.lower() for k in keys}]
            if not columns:
                results[name] = {}
                continue
            quoted = ['"'+c.replace('"', '""')+'"' for c in columns]
            key = ','.join('"'+k+'"' for k in keys)
            fields = ','.join(f'sum(hash(row({key}),{c})::HUGEINT)' for c in quoted)
            where = ' WHERE date <= ?' if name in TABLES else ''
            row = con.execute(f'SELECT {fields} FROM {source}'+where, [through] if where else []).fetchone()
            results[name] = {k: signature(v) for k, v in zip(columns, row)}
    return results


def release(shadow, data):
    if shadow:
        job = read(BASE/'delivered-shadow.json')
        require(re.fullmatch('sessions-[a-z0-9_]{8}', job['folder']), 'bad folder')
        session = date.fromisoformat(job['inputs']['sessions'][-1]).isoformat()
        root = BASE/job['folder']/session
        receipt = job['receipts'][-1]
    else:
        root = data/'reports/control-center/financial-analytics'
        receipt = read(root/'prefect-acceptance.json')
    sha, created, records = envelope(root, shadow)
    verified = receipt['sha256'] == sha and receipt['projects'] == 6
    private = None
    if shadow:
        archived = records['futures-analytics']['details']['archived_session_audit']
        # A current release has a delivery date independent of the last archived decision.
        verified &= (receipt['shadow_only'] is True and session == receipt['session'] == str(created.date())
                     and job['inputs'].get('decision_day') == archived['session']
                     and receipt['snapshot'] == records['moex-data']['details']['lake']['snapshot_id']
                     and archived['orders_sent'] is False
                     and all('availability' in r['details'] for r in records.values()))
        received = receipt['received_at']
        version = job['inputs']['version']
        require(re.fullmatch('[a-f0-9]{64}', version), 'bad private input')
        private = Path('/data/moex/private-inputs')/version
        validate_private(private)
    else:
        verified &= receipt['status'] == 'delivered' and stamp(receipt['generated_at']) == created
        received = receipt['accepted_at']
    return records, private, dict(sha256=sha, generated=created.isoformat(), received=received,
                                  verified=verified and stamp(received) >= created)


def registry(record, private):
    if private:
        raw = (private/'research/registry/control-center.json').read_bytes()
        rows = json.loads(raw)['publications']
        require(len(rows) == record['details']['publication_count'], 'registry count mismatch')
        version = digest(raw)
    else:
        rows = record['details']['publications']
        version = record['artifacts'][0]['sha256']
    dates = [date.fromisoformat(row['status_reviewed']) for row in rows]
    return min(dates).isoformat(), version, dict(count=len(rows), newest=max(dates).isoformat())


def portfolio_dates(workspace):
    """Keep only broker, date and source kind. Include statements even with no positions."""
    dates = {}
    for group in ('positions', 'statement_imports'):
        for row in workspace.get(group, []):
            broker = row['broker']
            key = broker if broker in ('vtb', 'tbank') else 'other'
            when = stamp(row['as_of']).date().isoformat()
            entry = dates.setdefault(key, dict(oldest=when, newest=when, statement=False))
            entry['oldest'] = min(when, entry['oldest'])
            entry['newest'] = max(when, entry['newest'])
            entry['statement'] |= group == 'statement_imports'
    return dates


def component(record, private, data, finance):
    name, details = record['name'], record['details']
    idx = PROJECTS.index(name)
    result = dict(source=SOURCES[idx], lag=LAGS[idx], provenance=ORIGINS[idx] if private else 'Windows',
                  autonomous=False, period=record['last_available_period'], version=record['input_version'],
                  quality=record['quality'], gaps=record['missing_periods'], state=record['state'],
                  errors=record['errors'], project_id=record['project_id'], problems=[],
                  observed_at=record['observed_at'], last_success=record['last_success'])
    evidence = {}
    if private:
        result['availability'] = details.get('availability', {})
        result['provenance'] = result['availability'].get('source', result['provenance'])
    try:
        if idx < 2:
            info = details['lake']
            require(str(info['snapshot_id']) == result['version'], 'snapshot mismatch')
            evidence = dict(datasets=info['datasets'], qc=info['latest_quality'],
                            metadata=[a['sha256'] for a in record['artifacts']])
            result['snapshot_at'] = info['snapshot_at']
            if idx == 1:
                result['backup'] = details.get('nas_backup', {}).get('status', 'unknown')
        elif idx == 2:
            manifest = details['revalidation']
            require(manifest['input_version'] == result['version'] and manifest['data_end'] == result['period'],
                    'backtest inputs')
            evidence = dict(kind='backtest', registry=details['registry_sha256'],
                            manifest=details['revalidation_manifest']['sha256'],
                            strategies=signature(manifest['strategies']), calculated=manifest['calculated_at'])
        elif idx == 3:
            day = date.fromisoformat(result['period'])
            if private and result['availability']:
                source = BASE/'mxi-shadow'/str(day)
                audit = decision_at(source, source/'outputs/mxi-forward-v1', day)
                result['received_at'] = read(source/'receipt.json')['received_at']
                require(result['received_at'] == details['archived_session_audit']['received_at'],
                        'Arrival time mismatch')
            else:
                audit = decision_at(data, finance/'futures-analytics/outputs/mxi-forward-v1', day)
            require(audit['pointer'] == result['version']
                    and audit['decision'] == details['last_decision']['decision_sha256']
                    and (not private or all(details['archived_session_audit'][k] == v for k, v in audit.items())),
                    'decision mismatch')
            evidence = dict(kind='forward_observation', **audit)
        elif idx == 4:
            if private:
                workspace = read(private/'portfolio/workspace/workspace.json')
                require(result['version'] == f"ducklake:{workspace['market']['snapshot_id']}:workspace:{workspace['id']}"
                        and result['period'] == workspace['as_of_min'][:10], 'workspace mismatch')
                evidence = dict(oldest=workspace['as_of_min'], newest=workspace['as_of_max'],
                                workspace=workspace['id'], market=workspace['market']['as_of'])
            else:
                evidence = dict(oldest=details['source_as_of_min'], newest=details['source_as_of_max'],
                                workspace=details['workspace_id'], market=details['market_as_of'])
                if details['missing_broker_count'] or details['source_error_count']:
                    result['problems'].append('portfolio_incomplete')
                folder = Path(os.environ['MOEX_PORTFOLIO_ROOT'])
                raw = (folder/'workspace/workspace.json').read_bytes()
                require(any(a['path'] == 'workspace/workspace.json' and a['sha256'] == digest(raw)
                            for a in details['calculations']), 'Workspace changed after release')
                workspace = json.loads(raw)
            require(evidence['workspace'] == workspace['id'], 'Wrong workspace')
            evidence['brokers'] = portfolio_dates(workspace)
        else:
            result['period'], result['version'], evidence = registry(record, private)
    except (OSError, KeyError, TypeError, IndexError, ValueError, RuntimeError, pl.exceptions.PolarsError) as exc:
        result['problems'].append('evidence_unverified:'+type(exc).__name__)
    result['evidence'] = evidence
    return result


def observe(shadow, through, day=None):
    data = Path(os.environ.get('MOEX_DATA_ROOT', 'F:/moex-data'))
    finance = BASE/'release/finance' if shadow else Path(__file__).resolve().parents[3]
    records, private, receipt = release(shadow, data)
    components = {k: component(records[k], private, data, finance) for k in PROJECTS}
    info = records['moexutils']['details']['lake']
    require(info == records['moex-data']['details']['lake'], 'inconsistent market snapshots')
    tables = fingerprints(info['snapshot_id'], through, info['datasets'])
    landing = None
    if shadow and day and (BASE/'mxi-shadow'/str(day)).is_dir():
        from mxi_landing import market_check
        with lake.session(read_only=True, initialize_if_missing=False) as con:
            con.execute("SET TimeZone='Europe/Moscow'")
            landing = market_check(con, BASE/'mxi-shadow', day)
    return dict(delivery=receipt, components=components, tables=tables, duckdb=duckdb.__version__, landing=landing,
                through=str(through), private_version=private.name if private else None)


def calendar(day):
    data = Path(os.environ.get('MOEX_DATA_ROOT', 'F:/moex-data'))
    root = data/'observations/mxi-20261024/deliveries'/str(day)
    meta = read(root/'pointer.json')
    path = root/'calendar.parquet'
    require(meta['session_date'] == str(day) and meta['calendar_complete_through'] >= str(day)
            and meta['calendar']['sha256'] == digest(path.read_bytes())
            and stamp(meta['calendar']['available_at']) <= datetime.combine(day, time(10), MSK),
            'unverified session calendar')
    dates = pl.read_parquet(path)['date'].to_list()
    require(dates == sorted(set(dates)) and day in dates and dates.index(day) > 0, 'not a confirmed trading day')
    return dates[dates.index(day)-1], meta['calendar']['sha256']


def freshness(name, item, day, through, generated):
    evidence = item['evidence']
    expected = through
    if name == 'futures-analytics':
        expected = day
    if name == 'research-program-2027':
        expected = day - timedelta(days=30)
    reasons = []
    try:
        if 'availability' in item:
            if not item['availability'].get('verified_at'):
                return 'unknown', ['availability_unknown']
            if stamp(item['availability']['verified_at']) > generated:
                return 'invalid', ['future_verification']
        if not item['version'] or not item['period']:
            return 'unknown', ['missing_period_or_version']
        period = date.fromisoformat(item['period'])
        if period > min(generated.date(), day):
            return 'invalid', ['future_input']
        if period < expected:
            reasons.append('period_before_'+str(expected))
        if name in PROJECTS[:2]:
            if item.get('snapshot_at') and stamp(item['snapshot_at']) > generated:
                return 'invalid', ['future_snapshot']
            dates = {d['table']: d['last'] for d in evidence['datasets']}
            if any(d and date.fromisoformat(d) > min(generated.date(), day) for d in dates.values()):
                return 'invalid', ['future_dataset']
            if any(not dates.get(t) for t in TABLES):
                return 'unknown', ['missing_dataset']
            reasons.extend('stale:'+t for t in TABLES if date.fromisoformat(dates[t]) < through)
            checked = stamp(evidence['qc']['checked_at'])
            if checked > generated:
                return 'invalid', ['future_qc']
            if checked.date() < through:
                reasons.append('old_qc')
            if evidence['qc']['status'] not in ('ok', 'issues'):
                return 'unknown', ['qc_unconfirmed']
        elif name == 'futures-analytics':
            if item.get('received_at'):
                received = stamp(item['received_at'])
                if not stamp(evidence['recorded_at']) <= received <= generated:
                    return 'invalid', ['inconsistent_receipt']
                reasons.append('archived_decision')
            if evidence['last_positions'] != str(through):
                reasons.append('position_period_mismatch')
            if stamp(evidence['available_at']) > datetime.combine(period, time(10), MSK):
                return 'invalid', ['late_mxi']
            if stamp(evidence['recorded_at']) > generated:
                return 'invalid', ['future_decision']
        elif name == 'vectorbt' and stamp(evidence['calculated']) > generated:
            return 'invalid', ['future_calculation']
        elif name == 'moex-analytics':
            if stamp(evidence['newest']) > generated or stamp(evidence['oldest']).date() != period:
                return 'invalid', ['inconsistent_workspace']
            reasons.extend('stale:'+key for key, row in evidence.get('brokers', {}).items()
                           if date.fromisoformat(row['oldest']) < through)
        elif name == 'research-program-2027' and date.fromisoformat(evidence['newest']) > generated.date():
            return 'invalid', ['future_review']
    except (ValueError, KeyError, TypeError):
        return 'unknown', reasons+['incomplete_evidence']
    if reasons:
        return 'stale', reasons
    if item['problems']:
        return 'unknown', ['unverified_source']
    return 'fresh', []


def differences(left, right):
    delta = {}
    for table in sorted(set(left) | set(right) | set(TABLES)):
        a, b = left.get(table), right.get(table)
        if not a or not b or 'error' in a or 'error' in b:
            delta[table] = ['unverified']
            continue
        issues = []
        if a['schema'] != b['schema'] or a['keys'] != b['keys']:
            issues.append('schema_or_keys')
        if a['duplicates'] or b['duplicates']:
            issues.append('duplicate_keys')
        if a['null_keys'] or b['null_keys']:
            issues.append('null_keys')
        for period in sorted(set(a['periods']) | set(b['periods'])):
            x, y = a['periods'].get(period), b['periods'].get(period)
            if x != y:
                issues.append(period+(':keys' if not x or not y or x[:2] != y[:2] else ':values'))
        if issues:
            delta[table] = issues
    return delta


def compare(windows, topton, day, through, now):
    require(through < day and windows['through'] == topton['through'] == str(through), 'different cutoffs')
    require(windows['duckdb'] == topton['duckdb'], 'incompatible DuckDB hashes')
    delta = differences(windows['tables'], topton['tables'])
    for side in (windows, topton):
        receipt = side['delivery']
        created = stamp(receipt['generated'])
        receipt['current'] = (receipt['verified'] and stamp(receipt['received']) <= now
                              and timedelta() <= now-created <= timedelta(minutes=90)
                              and created.date() == day)
        for name in PROJECTS:
            item = side['components'][name]
            item['freshness'], item['reasons'] = freshness(name, item, day, through, created)
            if name in PROJECTS[:2]:
                item['market_digest'] = signature({k: side['tables'].get(k) for k in TABLES})
    components = {}
    for name in PROJECTS:
        left, right = (s['components'][name] for s in (windows, topton))
        fields = ['project_id', 'period', 'quality', 'gaps', 'errors', 'state', 'problems']
        if name in PROJECTS[:2]:
            # Numeric snapshot IDs are local. Compare their contents instead.
            changed = ['market_content'] if set(TABLES).intersection(delta) else []
            for key in ('metadata', 'datasets', 'qc'):
                if left['evidence'].get(key) != right['evidence'].get(key):
                    changed.append(key)
            if name == 'moex-data':
                fields.append('backup')
        else:
            fields.extend(['version', 'evidence'])
            changed = []
        changed.extend(k for k in fields if left.get(k) != right.get(k))
        components[name] = dict(differences=changed, windows=left['freshness'], topton=right['freshness'])
    if topton.get('landing'):
        landed = topton['landing']
        expected = windows['components']['futures-analytics']['evidence']
        landed['matches_windows'] = (landed['session'] == str(day) and
                                     all(landed[k] == expected.get(k) for k in ('decision', 'pointer', 'rows')))
    return dict(session=str(day), through=str(through), windows=windows, topton=topton,
                components=components, lake_differences=delta, production_approved=False)


def needs_review(report):
    landing = report['topton'].get('landing')
    if landing and (not landing['matches_windows'] or not landing['received_by_cutoff']):
        return True
    for key in ('windows', 'topton'):
        side = report[key]
        if not side['delivery']['current']:
            return True
        for item in side['components'].values():
            if (item['freshness'] != 'fresh' or item['errors'] or item['problems']
                    or item['state'] in ('unknown', 'degraded', 'failed')
                    or item['quality']['status'] in ('warning', 'error')
                    or item['gaps'].get('dates')):
                return True
    return bool(report['lake_differences'] or any(c['differences'] for c in report['components'].values()))


def remote(through, sid=None, names=None):
    command = ('set -e; umask 077; source /data/moex/ops/market-env.sh; '
               'cd /data/moex/transition; env/bin/python - --remote '+str(through))
    if names:
        require(all(re.fullmatch('[a-zA-Z0-9_]+', n) for n in names), 'unsafe column request')
        command += ' --columns '+str(int(sid))+' '+' '.join(names)
    out = subprocess.check_output(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                                   '-o', 'ConnectTimeout=15', 'topton', command],
                                  input=Path(__file__).read_bytes(), timeout=1200)
    return json.loads(out)


def save_report(report, root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    raw = json.dumps(report, sort_keys=True, indent=2, allow_nan=False).encode()
    path = root/(digest(raw)+'.json')
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
        f.write(raw)
    tmp = Path(f.name)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            require(path.read_bytes() == raw, 'existing report damaged')
    finally:
        tmp.unlink()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remote', type=date.fromisoformat, help=argparse.SUPPRESS)
    parser.add_argument('--columns', nargs='+', help=argparse.SUPPRESS)
    parser.add_argument('--session', type=date.fromisoformat, default=datetime.now(MSK).date())
    args = parser.parse_args()
    if args.remote:
        result = (column_hashes(int(args.columns[0]), args.remote, args.columns[1:])
                  if args.columns else observe(True, args.remote, args.session))
        print(json.dumps(result, allow_nan=False))
        return
    from concurrent.futures import ThreadPoolExecutor
    day = args.session
    require(day == datetime.now(MSK).date(), 'live checks require today in Moscow')
    through, cal = calendar(day)
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(remote, through)
        windows = observe(False, through)
        topton = task.result()
    report = compare(windows, topton, day, through, datetime.now(MSK))
    names = [name for name, changes in report['lake_differences'].items()
             if all(change.endswith(':values') for change in changes)]
    if names:
        local = column_hashes(int(windows['components']['moex-data']['version']), through, names)
        other = remote(through, topton['components']['moex-data']['version'], names)
        report['changed_columns'] = {name: sorted(k for k in local[name] if local[name][k] != other[name][k])
                                     for name in names}
    report['calendar_sha256'] = cal
    report['audit_code_sha256'] = digest(Path(__file__).read_bytes())
    report['needs_review'] = needs_review(report)
    root = Path(os.environ.get('MOEX_DATA_ROOT', 'F:/moex-data'))
    path = save_report(report, root/'reports/financial-pairs'/str(day))
    print(path)
    print(json.dumps(report['components']))
    if topton['landing']:
        print('TOPTON MXI received:', topton['landing']['received_at'],
              'matches Windows:', topton['landing']['matches_windows'])
    print('DuckLake differences:', len(report['lake_differences']))
    if report['needs_review']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
