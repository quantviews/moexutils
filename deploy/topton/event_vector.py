"""Read the current event-driven VectorBT release without importing strategies."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def release(snapshot, period, now, root=None):
    if root is None:
        root = Path.home() / 'vectorbt-shadow/event-v1'
    state = root / 'engine/state'
    files = sorted((state / 'receipts').glob(f'????-??-??-{int(snapshot)}.json'))
    if not files:
        return None
    if len(files) != 1:
        raise ValueError('Ambiguous VectorBT receipts')
    receipt = json.loads(files[0].read_bytes())
    key = receipt['archive']
    if not re.fullmatch('[a-f0-9]{64}', key):
        raise ValueError('Invalid VectorBT archive')
    folder = state / key
    raw = (folder / 'vectorbt.json').read_bytes()
    if digest(raw) != receipt['sha256']:
        raise ValueError('VectorBT report checksum mismatch')
    row = json.loads(raw)
    details = row['details']
    run = details['revalidation']
    source = run['source']
    if not (re.fullmatch(r'ducklake:[0-9]+:sha256:[a-f0-9]{64}', run['version'])
            and run['archive'] == key and source['snapshot'] == snapshot
            and source['quotes'] == run['data_end'] == row['last_available_period'] == str(period)
            and run['version'] == row['input_version']
            and run['version'].startswith(f'ducklake:{snapshot}:sha256:')
            and datetime.fromisoformat(row['last_attempt']['started_at'])
            <= datetime.fromisoformat(run['calculated_at']) <= now
            and datetime.fromisoformat(row['observed_at']) <= now
            and details['orders_sent'] is False
            and len(run['strategies']) == len(details['strategies']) == 8
            and set(run['strategies']) == {s['name'] for s in details['strategies']}):
        raise ValueError('Inconsistent VectorBT snapshot, time or strategy set')
    for file, field in [('daily.parquet', 'daily_sha256'), ('targets.json', 'targets_sha256')]:
        if digest((folder / file).read_bytes()) != run[field]:
            raise ValueError('VectorBT result checksum mismatch')
    if row['last_attempt']['exit_code'] != 0 or row['last_attempt']['finished_at'] != run['calculated_at']:
        raise ValueError('Unfinished VectorBT calculation')
    run['snapshot_id'] = snapshot
    run['started_at'] = row['last_attempt']['started_at']
    row['last_success'] = row['last_attempt']
    run['input_version'] = row['input_version']
    details['report_sha256'] = receipt['sha256']
    return row
