"""Owner-only operational export. Source repositories, schedules and lake are read-only."""
import argparse
import ast
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path, PureWindowsPath
import re
import subprocess
import tempfile
import tomllib

import duckdb

from moexutils import nas_health

MSK = timezone(timedelta(hours=3))
PROJECTS = ('moexutils', 'moex-data', 'vectorbt', 'futures-analytics', 'moex-analytics', 'research-program-2027')
TABLES = ('stocks_adjusted', 'indexes', 'shares', 'indexes_all', 'bonds', 'futures',
          'currency', 'currency_fixings', 'options', 'futures_open_positions', 'stock_refdata')


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def artifact(path, root):
    path = Path(path)
    return {'path': path.relative_to(root).as_posix(), 'sha256': sha(path),
            'filesystem_modified_at': datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()}


def git_state(root):
    def run(*args):
        result = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True,
                                encoding='utf-8', errors='replace', timeout=20)
        return result.stdout.strip() if result.returncode == 0 else None
    top = run('rev-parse', '--show-toplevel')
    if top is None or Path(top).resolve() != Path(root).resolve():
        return dict(commit=None, branch=None, dirty=None, remote=None, state='not_a_repository')
    remote = run('remote', 'get-url', 'origin') or ''
    match = re.search(r'github\.com[:/]([\w.-]+/[\w.-]+)', remote)
    safe_remote = 'https://github.com/' + match[1].removesuffix('.git') if match else None
    commit = run('rev-parse', 'HEAD')
    return dict(commit=commit, branch=run('branch', '--show-current'),
                dirty=bool(run('status', '--porcelain')), remote=safe_remote,
                state='versioned' if commit else 'unborn')


def log_runs(text):
    """Never infer success from a start marker, mtime or a quality warning."""
    matches = list(re.finditer(r'^===== (start|exit (\d+)) (\d{2}\.\d{2}\.\d{4})\s+(\d+:\d+:\d+)', text, re.M))
    runs, current = [], None
    for m in matches:
        stamp = datetime.strptime(m[3] + ' ' + m[4], '%d.%m.%Y %H:%M:%S').replace(tzinfo=MSK).isoformat()
        if m[1] == 'start':
            if current:
                runs.append(current)
            current = dict(started_at=stamp, finished_at=None, status='incomplete', exit_code=None, offset=m.start())
        elif current:
            current.update(finished_at=stamp, exit_code=int(m[2]), status='success' if m[2] == '0' else 'failed')
            runs.append(current)
            current = None
    if current:
        runs.append(current)
    latest = runs[-1] if runs else None
    last_success = next((r for r in reversed(runs) if r['status'] == 'success'), None)
    body = text[latest['offset']:] if latest else ''
    findings = sorted(set(re.findall(r'^\s+\[([a-z_]+)\]', body, re.M)))
    def clean(r):
        return {k: v for k, v in r.items() if k != 'offset'} if r else None
    return clean(latest), clean(last_success), findings


def dependencies(root):
    path = root/'pyproject.toml'
    if not path.exists():
        return []
    from packaging.requirements import Requirement
    declared = tomllib.loads(path.read_text(encoding='utf-8'))['project'].get('dependencies', [])
    result = []
    for value in declared:
        req = Requirement(value)
        if req.marker and not req.marker.evaluate():
            continue
        try:
            version = md.version(req.name)
            state = 'installed' if version in req.specifier else 'incompatible'
        except md.PackageNotFoundError:
            version, state = None, 'missing'
        result.append(dict(name=req.name, requirement=str(req.specifier), version=version, status=state))
    return result


def schedules():
    command = """Get-ScheduledTask | Where-Object { $_.TaskName -match 'MOEX|MXI|Vector|Revalidation|Quantviews Financial Analytics delivery' } | ForEach-Object {
      $i = $_ | Get-ScheduledTaskInfo
      [pscustomobject]@{name=$_.TaskName;state=[string]$_.State;last_attempt=$(if($i.LastRunTime -and $i.LastRunTime.Year -gt 2000){$i.LastRunTime.ToUniversalTime().ToString('o')}else{$null});last_result=$i.LastTaskResult;next_run=$(if($i.NextRunTime){$i.NextRunTime.ToUniversalTime().ToString('o')}else{$null});logon_type=[string]$_.Principal.LogonType}
    } | ConvertTo-Json -Depth 3"""
    proc = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
                          capture_output=True, text=True, timeout=60)
    if proc.returncode:
        raise RuntimeError('scheduler_read_failed')
    data = json.loads(proc.stdout or '[]')
    return data if isinstance(data, list) else [data]


def lake_details():
    from moexutils import lake
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        snapshot, observed = con.execute("SELECT snapshot_id,snapshot_time FROM ducklake_snapshots('lake') ORDER BY snapshot_id DESC LIMIT 1").fetchone()
        existing = set(lake.tables(con))
        rows = []
        for table in TABLES:
            if table not in existing:
                rows.append(dict(table=table, status='missing', rows=None, first=None, last=None, missing_dates=None))
                continue
            source = f'lake.{table} AT (VERSION => {int(snapshot)})'
            count, first, last = con.execute(f'SELECT count(*),min(date),max(date) FROM {source}').fetchone()
            # A diagnostic proxy only, not a calendar assertion for other markets.
            missing = None
            if table in ('stocks_adjusted', 'bonds', 'futures', 'shares', 'options') and first:
                missing = [str(r[0]) for r in con.execute(
                    f"SELECT DISTINCT date FROM lake.indexes AT (VERSION => {int(snapshot)}) "
                    f"WHERE ticker='IMOEX' AND date >= greatest(?::DATE, (SELECT max(date) FROM lake.indexes AT (VERSION => {int(snapshot)}))-INTERVAL 30 DAY) "
                    f'EXCEPT SELECT DISTINCT date FROM {source} ORDER BY date', [first]).fetchall()]
            rows.append(dict(table=table, status='observed', rows=count, first=str(first) if first else None,
                             last=str(last) if last else None, missing_dates=missing))
        pins = con.execute('SELECT snapshot_id FROM lake.snapshot_pins ORDER BY snapshot_id').fetchall() if 'snapshot_pins' in existing else []
        qc = None
        if {'update_runs', 'quality_log'} <= existing:
            run = con.execute(f'SELECT run_id, finished, mode, status FROM lake.update_runs AT (VERSION => {int(snapshot)}) ORDER BY run_id DESC LIMIT 1').fetchone()
            if run:
                findings = con.execute(f'SELECT "check", object FROM lake.quality_log AT (VERSION => {int(snapshot)}) WHERE run_id = ? ORDER BY "check", object', [run[0]]).fetchall()
                qc = dict(checked_at=run[1].replace(tzinfo=MSK).isoformat(), mode=run[2], status=run[3],
                          findings=[dict(check=r[0], object=r[1]) for r in findings])
        return dict(snapshot_id=int(snapshot), snapshot_at=observed.isoformat(), datasets=rows,
                    latest_quality=qc,
                    pinned_snapshots=[r[0] for r in pins], gap_basis='Observed IMOEX dates, trailing 30 calendar days; not proof of another market calendar')


def vector_details(root):
    source = root/'src/registry.py'
    strategies = []
    # Literal AST extraction avoids importing strategy/model code while exporting.
    for node in ast.walk(ast.parse(source.read_text(encoding='utf-8'))):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != 'StrategySpec':
            continue
        row = {}
        for key, arg in zip(('name', 'category', 'status', 'family', 'hypothesis'), node.args):
            row[key] = ast.literal_eval(arg)
        for kw in node.keywords:
            if kw.arg in ('name', 'status', 'category', 'family', 'hypothesis', 'frozen_params', 'accepted', 'supersedes'):
                row[kw.arg] = ast.literal_eval(kw.value)
        strategies.append(row)
    files = sorted((root/'outputs/snapshots').glob('*/manifest.json'))
    latest = read(files[-1]) if files else {}
    reports = []
    for path in sorted((root/'outputs').glob('report_strategy_*.json')):
        doc = read(path)
        reports.append(dict(name=doc.get('name'), run=doc.get('run'),
                            effective_params=doc.get('effective_params'), frozen_mismatch=doc.get('frozen_mismatch'),
                            artifact=artifact(path, root)))
    return dict(strategies=strategies, registry_sha256=sha(source),
                revalidation=latest, revalidation_manifest=artifact(files[-1], root) if files else None,
                reports=reports, limitations=[
                'Close-based execution; no point-in-time index membership proof; no parameter changes made'])


def strategy_cards(root):
    path = root / 'configs/strategy-cards.json'
    if not path.is_file():
        return None
    doc = read(path)
    if doc['version'] != 1:
        raise ValueError('Unknown strategy card version')
    cards = [{key: card[key] for key in ('id', 'title', 'status')} for card in doc['cards']]
    if len({card['id'] for card in cards}) != len(cards):
        raise ValueError('Duplicate strategy card')
    return dict(edition=doc['edition'], cards=cards)


def decision_version(root, event):
    """Follow the recorded decision, including its frozen inputs, even after latest.json advances."""
    digest = event.get('decision_sha256')
    if not digest:
        return None
    path = (root/'decisions'/PureWindowsPath(event['decision']).name).resolve()
    if path.parent != (root/'decisions').resolve() or sha(path) != digest:
        raise ValueError('MXI decision checksum mismatch')
    decision = read(path)
    version = decision['input_pointer_sha256']
    if not re.fullmatch('[a-f0-9]{64}', version):
        raise ValueError('Invalid MXI pointer digest')
    for kind in ('positions', 'calendar', 'tradable'):
        expected = decision['source_files'][kind]['sha256']
        if (not re.fullmatch('[a-f0-9]{64}', expected)
                or expected != decision['input_metadata'][kind]['sha256']
                or sha(root/'inputs'/(expected+'.parquet')) != expected):
            raise ValueError('MXI frozen input checksum mismatch')
    return dict(session=decision['session_date'], decision_sha256=digest, input_version=version,
                available_at=decision['input_metadata']['available_at'])


def mxi_path(data_root, name):
    """Resolve copied Windows inputs without modifying the signed pointer."""
    origin = PureWindowsPath('F:/moex-data')
    win = PureWindowsPath(name)
    if win.is_relative_to(origin):
        relative = win.relative_to(origin)
        if '..' in relative.parts or any(':' in p for p in relative.parts):
            raise ValueError('Unsafe MXI path')
        path = data_root.joinpath(*relative.parts)
    else:
        path = Path(name)
        if not path.is_absolute():
            raise ValueError('Expected absolute MXI path')
    path = path.resolve()
    if not path.is_relative_to(data_root.resolve()):
        raise ValueError('MXI artifact outside data root')
    return path


def paper_observation(futures_root, calendar, input_session, at):
    """Report only confirmed observations. v1 is an unrelated archive."""
    root = futures_root / 'outputs/mxi-paper-v2'
    result = dict(version=2, session=None, status='unconfirmed', orders_sent=None,
                  reason='paper_unverified', first_session=None, missing_session=None,
                  unrecorded_sessions=[])
    try:
        def day(value):
            if datetime.strptime(value, '%Y-%m-%d').date().isoformat() != value:
                raise ValueError('Invalid day')
            return value
        policy = read(futures_root/'configs/mxi-paper-v2-start.json')
        after = day(policy['after_session'])
        result['unrecorded_sessions'] = [day(d) for d in policy['unrecorded_sessions']]
        current = at.astimezone(MSK)
        today = current.date().isoformat()
        latest = day(input_session)
        if not calendar or latest not in calendar or latest > today:
            return result
        dates = sorted(d for d in calendar if after < d <= latest)
        anchor = root/'start.json'
        if not anchor.exists():
            if any(any((root / k).glob('*.json')) for k in ('days', 'intents', 'targets')):
                return result
            if dates and (dates[0] < today or current.strftime('%H:%M') >= '10:05'):
                return dict(result, status='blocked', reason='missing_intent', missing_session=dates[0])
            return dict(result, status='pending_start', reason='awaiting_verified_session')
        first = day(read(anchor)['first_session'])
        if not dates or first != dates[0]:
            return result
        result['first_session'] = first
        for d in dates:
            path = root/'intents'/f'{d}.json'
            if not path.exists():
                if d == today and current.strftime('%H:%M') < '10:05':
                    return dict(result, status='pending', reason='awaiting_intent')
                return dict(result, status='blocked', reason='missing_intent', missing_session=d)
            entry = read(path)
            if entry['session'] != d or entry.get('orders_sent') is not False:
                return result
            status = entry['status']
            if status not in ('target_ready', 'blocked', 'blocked_no_signal'):
                return result
            if d != dates[-1] and not (root/'days'/f'{d}.json').is_file():
                return dict(result, status='blocked', reason='missing_valuation', missing_session=d)
        return dict(result, session=dates[-1], status=status, orders_sent=False,
                    reason=None if status == 'target_ready' else 'paper_blocked')
    except (ValueError, KeyError, TypeError, OSError, AttributeError):
        return result


def mxi_details(data_root, futures_root):
    folder = data_root/'reports/mxi-forward-input'
    pointer, status = read(folder/'latest.json'), read(folder/'status.json')
    hashes = {}
    for key in ('positions', 'calendar', 'tradable'):
        path = mxi_path(data_root, pointer[key]['path'])
        hashes[key] = sha(path) == pointer[key]['sha256']
    files = sorted((futures_root/'outputs/mxi-forward-v1/events').glob('*.json'))
    event = read(files[-1]) if files else {}
    successful = [read(p) for p in files]
    successful = [d for d in successful if d.get('status') == 'signal_recorded']
    deliveries = data_root/'observations/mxi-20261024/deliveries'
    blocked = []
    import polars as pl
    calendar_dates = set(str(d) for d in pl.read_parquet(mxi_path(data_root, pointer['calendar']['path']))['date']) if hashes['calendar'] else set()
    for path in sorted(deliveries.glob('*/status.json')):
        d = read(path)
        if not d.get('published_ready'):
            blocked.append(dict(session_date=d.get('session_date'), reason=d.get('reason'),
                                confirmed_session=d.get('session_date') in calendar_dates))
    recorded = decision_version(futures_root/'outputs/mxi-forward-v1', successful[-1]) if successful else None
    return dict(last_decision=recorded, input_session=pointer['session_date'], available_at=pointer['available_at'],
                calendar_complete_through=pointer['calendar_complete_through'], checksums=hashes,
                delivery={k: status.get(k) for k in ('session_date', 'checked_at', 'status', 'published_ready', 'reason')},
                signal={k: event.get(k) for k in ('recorded_at', 'status', 'orders_sent', 'reason')},
                last_signal_success=successful[-1].get('recorded_at') if successful else None,
                paper=paper_observation(futures_root, calendar_dates, pointer['session_date'], datetime.now(MSK)),
                blocked_deliveries=blocked, limitations=['Blocked dates include non-sessions; not all are missed trading decisions'])


def portfolio_details(root, workspace=None):
    path = root/'workspace/refresh-status.json'
    doc = read(path)
    if workspace is None:
        workspace = read(root/'workspace/workspace.json')
    market = workspace.get('market') or {}
    files = ('workspace.json', 'position-returns.json', 'portfolio-curve-map.json', 'nav-history.json')
    return dict(state=doc.get('state'), started_at=doc.get('started_at'), completed_at=doc.get('completed_at'),
                calendar={k: doc.get('calendar', {}).get(k) for k in ('allowed', 'date', 'exchange')},
                workspace_id=workspace.get('id'), market_snapshot_id=market.get('snapshot_id'),
                market_as_of=market.get('as_of'),
                source_as_of_min=workspace.get('as_of_min'), source_as_of_max=workspace.get('as_of_max'),
                snapshot_skew_hours=workspace.get('snapshot_skew_hours'),
                source_error_count=len(workspace.get('source_errors') or []),
                missing_broker_count=len(workspace.get('missing_brokers') or []),
                calculations=[artifact(root/'workspace'/name, root) for name in files if (root/'workspace'/name).is_file()],
                limitations=['Portfolio amounts, positions, account identifiers and credentials are not exported'])


def shadow_reconciliation(path):
    """Allow-list the last incident, without exporting run paths or NAS identifiers."""
    data = json.loads(Path(path).read_bytes())
    allowed = {'update_failed', 'waiting_for_reconciliation', 'reconciliation_failed',
               'recovered', 'backup_failed', 'backup_verified'}
    events = data['events']
    if (not events or data['status'] != events[-1]['status']
            or any(e['status'] not in allowed or e['stage'] not in
                   ('reconcile', 'prepare', 'publish', 'restore', 'record_qc', 'complete') for e in events)
            or data['original'] not in ('update_failed', 'bond_size')
            or not re.fullmatch('[a-f0-9]{64}', data['run_id'])):
        raise ValueError('Invalid recovery status')
    def stamp(value):
        d = datetime.fromisoformat(value)
        if d.tzinfo is None:
            raise ValueError('Missing recovery timezone')
        return d.astimezone(MSK).isoformat()

    return dict(scope='shadow', session=datetime.fromisoformat(data['day']).date().isoformat(),
                period=datetime.fromisoformat(data['period']).date().isoformat() if data.get('period') else None,
                original=data['original'], run_id=data['run_id'], status=data['status'],
                attempts=[stamp(a['started']) for a in data['attempts']],
                history=[dict(status=e['status'], stage=e['stage'], at=stamp(e['at']),
                              version=int(e['version']) if e.get('version') else None) for e in events],
                consumer='unverified')


def collect(inventory_root, finance_root, research_root, data_root, portfolio_root, *,
            with_lake=True, mxi_archive=None):
    projects, datasets = read(inventory_root/'projects.yaml'), read(inventory_root/'datasets.yaml')
    by_name = {name: [r for r in projects if r['name'] == name] for name in PROJECTS}
    if any(len(v) != 1 for v in by_name.values()):
        raise ValueError('Missing or ambiguous Infrastructure project ID')
    try:
        tasks, task_error = schedules(), None
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        tasks, task_error = [], 'scheduler_unavailable'
    records = []
    for name in PROJECTS:
        p = by_name[name][0]
        root = data_root if name == 'moex-data' else research_root if name == 'research-program-2027' else finance_root/name
        if name in ('futures-analytics', 'moex-analytics') and os.name == 'nt':
            root = Path(os.environ.get(name.upper().replace('-', '_') + '_ROOT', root))
        record = dict(project_id=p['id'], name=name, purpose=p.get('purpose'), observed_at=now(), state='unknown',
            code=git_state(root), last_attempt=None, last_success=None, input_version=None,
            last_available_period=None, quality=dict(status='unknown', findings=[]),
            missing_periods=dict(status='unknown', dates=[]), dependencies=dependencies(root),
            datasets=[r['id'] for r in datasets if r['project_id'] == p['id']],
            schedules=[], artifacts=[], details={}, errors=[])
        pattern = {'moexutils': 'MOEX ', 'moex-data': 'MOEX data nightly', 'futures-analytics': 'FuturesAnalytics-',
                   'moex-analytics': 'MoexAnalytics-', 'vectorbt': 'MOEX-Revalidation'}.get(name)
        record['schedules'] = [t for t in tasks if (pattern and t['name'].startswith(pattern))
                               or (name == 'moexutils' and t['name'] == 'Quantviews Financial Analytics delivery')]
        if task_error:
            record['errors'].append(task_error)
        try:
            if name in ('moexutils', 'moex-data'):
                log = (finance_root/'moexutils/logs/update.log').read_text(encoding='utf-8-sig', errors='replace')
                attempt, success, findings = log_runs(log)
                record.update(last_attempt=attempt, last_success=success,
                              quality=dict(status='warning' if findings else 'observed', findings=findings))
                if name == 'moexutils':
                    record['artifacts'] = [artifact(finance_root/'moexutils'/f, finance_root/'moexutils')
                        for f in ('metadata/splits.csv', 'metadata/renames.csv', 'metadata/trading_restrictions.json')]
                    record['details']['corporate_actions'] = dict(corrected_snapshot=29889,
                        method='Event dates aligned with share-count snapshots; not point-in-time publication history')
                if with_lake:
                    lake_info = lake_details() if name == 'moexutils' else deepcopy(records[0]['details'].get('lake'))
                    if lake_info is None:
                        raise ValueError('Lake observation unavailable')
                    record['details']['lake'] = lake_info
                    record['details']['nightly_quality_findings'] = findings
                    if lake_info.get('latest_quality'):
                        findings = sorted({r['check'] for r in lake_info['latest_quality']['findings']})
                        if lake_info['latest_quality']['status'] == 'error':
                            findings.append('latest_quality_run_error')
                        record['quality'] = dict(status='warning' if findings else 'observed', findings=findings)
                    record['details']['limitations'] = ['Quality is the last persisted check, not a new check on every export. PIKK trading restriction is confirmed only through the reviewed date in metadata; no delisting is inferred.']
                    record['details']['review_notes'] = []
                    if 'stock_trading_restricted' in findings:
                        record['details']['review_notes'].append('Отсутствие цен связано с проверенным ограничением торгов; это не подтверждение делистинга и не пропуск загрузчика. Граница проверки указана в metadata/trading_restrictions.json.')
                    if 'currency_fixings_stale' not in findings and 'currency_fixings_stale' in record['details']['nightly_quality_findings']:
                        record['details']['review_notes'].append('Последняя проверка больше не выявляет отставания валютных фиксингов. Предупреждение ночного запуска сохранено в истории.')
                    record['input_version'] = str(lake_info['snapshot_id'])
                    record['last_available_period'] = next((d['last'] for d in lake_info['datasets'] if d['table'] == 'stocks_adjusted'), None)
                    gaps = sorted({d for item in lake_info['datasets'] for d in item.get('missing_dates') or []})
                    record['missing_periods'] = dict(status='diagnostic_proxy', dates=gaps)
                record['state'] = 'degraded' if findings or not attempt or attempt['status'] != 'success' else 'ok'
            elif name == 'vectorbt':
                detail = vector_details(root)
                record['details'] = detail
                record['last_available_period'] = detail['revalidation'].get('data_end')
                manifest = detail['revalidation']
                record['input_version'] = manifest.get('input_version')
                record['artifacts'] = [detail['revalidation_manifest']] if detail['revalidation_manifest'] else []
                if not record['input_version']:
                    record['errors'].append('input_snapshot_unknown')
                if manifest.get('started_at') and manifest.get('calculated_at'):
                    run = dict(started_at=manifest['started_at'], finished_at=manifest['calculated_at'],
                               status='returns_calculated', exit_code=None)
                    record.update(last_attempt=run, last_success=run)
                else:
                    record['errors'].append('run_times_unknown')
                mismatches = [r['name'] for r in detail['reports'] if r.get('frozen_mismatch')]
                record['quality'] = dict(status='warning' if mismatches else 'unknown',
                                        findings=['saved_experiment_parameter_mismatch:' + n for n in mismatches])
                detail['limitations'].append('Saved standalone reports are experiments, not proof of the latest frozen revalidation. Do not mix their returns with registry results.')
                detail['review_notes'] = [f'Параметры отдельных сохранённых экспериментов отличаются от frozen: {", ".join(mismatches)}. Их результаты нельзя считать результатами реестра.'] if mismatches else []
                record['state'] = 'degraded' if record['errors'] or mismatches else 'observed'
            elif name == 'futures-analytics':
                try:
                    record['details']['strategy_cards'] = strategy_cards(root)
                except (OSError, ValueError, KeyError, TypeError):
                    record['errors'].append('strategy_cards_unavailable')
                d = mxi_details(data_root, root) if mxi_archive is None else mxi_details(mxi_archive, mxi_archive)
                record['details'].update(d)
                decision = d['last_decision']
                if decision:
                    record['input_version'] = decision['input_version']
                    record['last_available_period'] = decision['session']
                else:
                    record['errors'].append('decision_version_unknown')
                record['last_attempt'] = dict(started_at=d['signal']['recorded_at'], finished_at=None,
                                              status=d['signal']['status'], exit_code=None)
                if d['last_signal_success']:
                    record['last_success'] = dict(started_at=d['last_signal_success'], finished_at=None,
                        status='signal_recorded', exit_code=None)
                record['missing_periods'] = dict(status='confirmed_session_blocked_deliveries',
                    dates=[b['session_date'] for b in d['blocked_deliveries'] if b['confirmed_session']])
                record['quality'] = dict(status='verified' if all(d['checksums'].values()) else 'failed', findings=[])
                record['state'] = 'degraded' if (d['paper']['status'] != 'target_ready' or bool(record['errors'])
                    or d['signal']['status'] not in ('signal_recorded', 'already_recorded')
                    or not all(d['checksums'].values())) else 'ok'
            elif name == 'moex-analytics':
                workspace = read(portfolio_root/'workspace/workspace.json')
                d = portfolio_details(portfolio_root, workspace)
                record['details'] = d
                d['research_notebooks'] = [name for name in ('momentum-strategy', 'arima-analysis')
                                           if (root / 'marimo' / (name + '.py')).is_file()]
                record['last_available_period'] = d['source_as_of_min'][:10] if d['source_as_of_min'] else None
                attempt = dict(started_at=d['started_at'], finished_at=d['completed_at'], status=d['state'], exit_code=None)
                record['last_attempt'] = attempt
                if d['state'] == 'complete':
                    record['last_success'] = attempt
                record['artifacts'] = d['calculations']
                record['state'] = 'observed' if d['state'] == 'complete' else 'degraded'
                sid = d['market_snapshot_id']
                if type(sid) is int and sid >= 0 and re.fullmatch('[a-f0-9]{64}', d['workspace_id'] or ''):
                    record['input_version'] = f"ducklake:{sid}:workspace:{d['workspace_id']}"
                else:
                    record['errors'].append('market_input_version_not_reported')
                alignment = []
                for path in sorted((portfolio_root/'workspace').glob('*.json')):
                    if path.stat().st_size > 30_000_000:
                        continue
                    try:
                        calc = read(path)
                        if isinstance(calc, dict) and 'workspace_id' in calc:
                            scope = ('archive' if '.previous' in path.stem or re.search(r'20\d{6}', path.stem)
                                     else 'research' if path.stem.endswith('-study') or path.stem in ('historical-credit-evidence', 'payment-evidence', 'spread-regime-audit')
                                     else 'current_calculation')
                            alignment.append(dict(name=path.stem, scope=scope, current_workspace=calc['workspace_id'] == workspace.get('id')))
                    except (ValueError, OSError):
                        record['errors'].append('unreadable_calculation:' + path.stem)
                record['details']['calculation_alignment'] = alignment
                stale = [c['name'] for c in alignment if not c['current_workspace'] and c['scope'] == 'current_calculation']
                d['limitations'].append('Archive/research workspace differences are not current-calculation failures. Current replacements and orderbooks from a different workspace require refresh before decisions; aligned return reports do not validate broker-date coverage.')
                aligned = [c['name'] for c in alignment if c['current_workspace'] and c['scope'] == 'current_calculation']
                d['review_notes'] = [f'Совпадают с рабочим снимком: {len(aligned)} расчётов. Требуют пересборки: {len(stale)}. Архивы и исследования проверяются отдельно.',
                    'До пересборки не использовать старые стаканы, замены и годовые прогнозы для новых решений. Совпадение workspace_id не доказывает общую дату брокерских остатков.']
                record['quality'] = dict(status='warning' if stale else 'unknown',
                                        findings=['different_workspace:' + n for n in stale])
                record['state'] = 'degraded' if record['errors'] or stale else record['state']
            else:
                path = root/'registry/control-center.json'
                d = read(path)
                record['artifacts'] = [artifact(path, root)]
                record['details']['publications'] = [{k: r.get(k) for k in ('id', 'status', 'status_reviewed', 'blockers')}
                                                    for r in d['publications']]
                record['state'] = 'observed'
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, duckdb.Error) as exc:
            record['errors'].append('source_unavailable:' + type(exc).__name__)
            record['state'] = 'unknown'
        if any(d['status'] != 'installed' for d in record['dependencies']):
            record['errors'].append('dependency_requirements_not_satisfied')
            if record['state'] == 'ok':
                record['state'] = 'degraded'
        if name == 'moex-data':
            local = Path(os.environ.get('LOCALAPPDATA') or Path.home()/'AppData/Local')
            nas_health.attach(record, local/'Quantviews/MoexBackup/latest.json',
                              tasks, datetime.now(MSK))
        if name == 'moexutils' and os.environ.get('MOEX_SHADOW_RECOVERY'):
            try:
                record['details']['last_shadow_reconciliation'] = shadow_reconciliation(os.environ['MOEX_SHADOW_RECOVERY'])
            except (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError):
                record['errors'].append('shadow_reconciliation_unavailable')
        records.append(record)
    return dict(schema_version=1, source_id='financial_analytics', audience='owner', zone_id='zone-personal',
                generated_at=now(), infrastructure_version=sha(inventory_root/'projects.yaml'), records=records)


def publish(doc, destination):
    """Immutable content-addressed release; only the pointer is replaced."""
    destination.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf-8')
    digest = hashlib.sha256(payload).hexdigest()
    name = f'result-{digest}.json'
    path = destination/name
    if path.exists() and sha(path) != digest:
        raise ValueError('Existing immutable export checksum mismatch')
    if not path.exists():
        with path.open('xb') as f:
            f.write(payload)
    pointer = dict(schema_version=1, source_id=doc['source_id'], audience='owner', result_ref=name,
                   sha256=digest, generated_at=doc['generated_at'])
    with tempfile.NamedTemporaryFile('w', dir=destination, encoding='utf-8', delete=False) as f:
        json.dump(pointer, f, ensure_ascii=False)
        temporary = Path(f.name)
    os.replace(temporary, destination/'latest.json')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, legacy in [('inventory', 'F:/Dropbox/marcel/infrastructure/inventory'),
                        ('finance', 'F:/Yandex.Disk/FINANCE'),
                        ('research', 'F:/Dropbox/marcel/research-program-2027'),
                        ('data', 'F:/moex-data'), ('portfolio', 'F:/data/rl/portfolio')]:
        default = os.environ.get(f'MOEX_{key.upper()}_ROOT') or (legacy if os.name == 'nt' else None)
        parser.add_argument(f'--{key}-root', type=Path, default=default, required=not default)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # lake reads this variable on import, after command-line configuration.
    os.environ['MOEX_DATA_ROOT'] = str(args.data_root)
    doc = collect(args.inventory_root, args.finance_root, args.research_root, args.data_root, args.portfolio_root)
    from jsonschema import Draft202012Validator, FormatChecker
    schema = read(Path(__file__).with_name('financial-analytics.schema.json'))
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(doc)
    print(publish(doc, args.output))


if __name__ == '__main__':
    main()
