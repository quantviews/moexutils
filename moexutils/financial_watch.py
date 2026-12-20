"""Independent local check of the nightly writer and verified event delivery."""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re

import requests

from moexutils.control_center import MSK, log_runs

BASE = Path(os.environ.get('MOEX_DATA_ROOT', 'F:/moex-data'))/'reports/control-center/financial-analytics'
ENV = Path(os.environ.get('MOEX_PORTFOLIO_ROOT', 'F:/data/rl/portfolio'))/'.env'
LOG = Path(__file__).resolve().parents[1] / 'logs/update.log'


def due(now):
    slot = now.astimezone(MSK).replace(hour=0, minute=30, second=0, microsecond=0)
    while slot.weekday() not in range(1, 6) or now < slot + timedelta(minutes=35):
        slot -= timedelta(days=1)
    return slot


def writer(text, now):
    run, ok, _ = log_runs(text)
    if run and run['status'] == 'failed':
        return {'nightly': f"Ночное обновление завершилось с кодом {run['exit_code']}. Откройте logs/update.log."}
    if not ok or datetime.fromisoformat(ok['started_at']) < due(now):
        return {'nightly': 'Нет успешного ночного обновления. Проверить MOEX data nightly и logs/update.log.'}
    return {}


def accepted(base):
    receipt = json.loads((base/'prefect-acceptance.json').read_bytes())
    digest = receipt['sha256']
    if not re.fullmatch('[a-f0-9]{64}', digest) or receipt['status'] != 'delivered':
        raise ValueError('receipt')
    raw = (base/f'result-{digest}.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('digest')
    doc = json.loads(raw)
    if doc['generated_at'] != receipt['generated_at']:
        raise ValueError('timestamp')
    return datetime.fromisoformat(doc['generated_at']), next(r for r in doc['records'] if r['name'] == 'moexutils')


def freshness(stamp, record, now):
    local = stamp.astimezone(MSK)
    slots = [local.replace(hour=h, minute=15, second=0, microsecond=0) for h in (1, 19)]
    next_slot = next((t for t in slots if t > local), slots[0] + timedelta(days=1))
    if not stamp <= now <= next_slot + timedelta(minutes=45):
        return {'delivery': 'Нет подтверждения контрольной доставки. Проверить Worker, SSH и financial-delivery в Prefect.'}
    lake = record['details']['lake']
    qc = lake['latest_quality']
    issues = {}
    if not qc or qc['status'] == 'error' or datetime.fromisoformat(qc['checked_at']) < due(stamp):
        issues['qc'] = 'Нет успешной свежей проверки DuckLake. Проверить update_runs и quality_log.'
    for item in (qc or {}).get('findings', []):
        key = item['check']
        if key.endswith(('_stale', '_gaps')):
            issues['data:' + key] = f"Проверить данные MOEX ({key}) в quality_log."
    tables = {r['table']: r for r in lake['datasets']}
    for name in ('stocks_adjusted', 'indexes', 'bonds', 'futures'):
        row = tables.get(name)
        if not row or row['status'] != 'observed' or not row['last']:
            issues[name] = f'Нет доступных данных {name}. Проверить загрузку DuckLake.'
        elif name == 'stocks_adjusted' and row['last'] < (tables.get('shares', {}).get('last') or ''):
            issues[name] = 'Пересчитанные акции отстают от исходных котировок. Проверить пересчёт.'
    return issues


def delivery_failed():
    # Inspect the latest finished delivery, never trigger a run.
    from moexutils.soyo_worker import API
    try:
        with requests.Session() as session:
            session.trust_env = False
            result = session.post(API + '/flow_runs/filter', timeout=5, json={
                'flows': {'name': {'any_': ['financial-delivery']}},
                'flow_runs': {'state': {'type': {'any_': ['COMPLETED', 'FAILED', 'CRASHED', 'CANCELLED']}}},
                'sort': 'EXPECTED_START_TIME_DESC', 'limit': 1})
            result.raise_for_status()
            rows = result.json()
            return bool(rows and rows[0]['state_type'] != 'COMPLETED')
    except (requests.RequestException, ValueError, KeyError, TypeError):
        # A temporary tunnel restart is covered by the independent receipt timer.
        return None


def collect(now):
    try:
        problems = writer(LOG.read_text(encoding='utf-8-sig', errors='replace'), now)
    except (OSError, ValueError):
        problems = {'nightly': 'Недоступен журнал MOEX. Проверить logs/update.log.'}
    try:
        problems.update(freshness(*accepted(BASE), now))
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        problems['delivery'] = 'Не удалось проверить принятую сводку MOEX. Проверить квитанцию и SHA-256.'
    failed = delivery_failed()
    if failed:
        problems['delivery'] = 'Сбой передачи MOEX на SOYO. Проверить последний запуск financial-delivery в Prefect.'
    return problems, failed


def credentials():
    pairs = {}
    for line in ENV.read_text(encoding='utf-8-sig').splitlines():
        key, _, value = line.partition('=')
        pairs[key.strip()] = value.strip().strip("'\"")
    token, chat = pairs['TELEGRAM_BOT_TOKEN'], pairs['TELEGRAM_CHAT_ID']
    if not re.fullmatch(r'\d+:[\w-]+', token) or not chat.isdigit() or chat == token.split(':')[0]:
        raise ValueError('Invalid bot configuration')
    return token, chat


def send(text):
    token, chat = credentials()
    try:
        response = requests.post(f'https://api.telegram.org/bot{token}/sendMessage',
                                 json={'chat_id': chat, 'text': text}, timeout=15, allow_redirects=False)
        return response.status_code == 200 and response.json()['ok'] is True
    except (requests.RequestException, ValueError, KeyError):
        return False


def notify(path, problems, now, deliver, failed=False):
    old = json.loads(path.read_bytes())['active'] if path.exists() else []
    active = set(problems)
    if failed is None and 'delivery' in old:
        active.add('delivery')
    if 'delivery' in problems:
        active.update(key for key in old if key != 'nightly')
    new = sorted(set(problems).difference(old))
    if new and not deliver('MOEX · ' + '\n'.join(problems[k] for k in new)[:3500]):
        raise RuntimeError('Delivery not confirmed')
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(active=sorted(active), checked_at=now.isoformat())), encoding='utf8')
    os.replace(temp, path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notify', action='store_true')
    args = parser.parse_args()
    now = datetime.now(MSK)
    problems, failed = collect(now)
    credentials()
    print('Active:', sorted(problems))
    if args.notify:
        notify(BASE/'watch-status.json', problems, now, send, failed)
