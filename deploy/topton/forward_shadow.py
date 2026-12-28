"""Manual shadow entry point. No historical dates, scheduling or orders."""
from datetime import datetime, time, timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

MSK = ZoneInfo('Europe/Moscow')


def window(now):
    local = now.astimezone(MSK)
    cutoff = datetime.combine(local.date(), time(10), tzinfo=MSK)
    return cutoff <= local <= cutoff + timedelta(minutes=5)


def verify(data, now):
    import polars as pl
    day = now.astimezone(MSK).date()
    cutoff = datetime.combine(day, time(10), tzinfo=MSK)
    loc = data / 'observations/mxi-20261024/deliveries' / str(day)
    raw = (loc / 'pointer.json').read_bytes()
    meta = json.loads(raw)
    status = json.loads((loc / 'status.json').read_bytes())
    if not ((data / 'reports/mxi-forward-input/latest.json').read_bytes() == raw
            and status['published_ready'] is True
            and meta['session_date'] == status['session_date'] == str(day)
            and meta['calendar_complete_through'] >= str(day) and meta['calendar_source']
            and datetime.fromisoformat(meta['available_at']) <= cutoff):
        raise ValueError('Late or unconfirmed MXI delivery')
    frames = {}
    for kind in ('calendar', 'tradable', 'positions'):
        spec = meta[kind]
        f = loc / (kind + '.parquet')
        content = f.read_bytes()
        if (Path(spec['path']) != f or f.is_symlink()
                or hashlib.sha256(content).hexdigest() != spec['sha256']
                or datetime.fromisoformat(spec['available_at']) > cutoff):
            raise ValueError('Invalid MXI source')
        frames[kind] = pl.read_parquet(content)
    pos = frames['positions']
    dates = frames['calendar']['date'].to_list()
    if not (dates == sorted(set(dates)) and day in dates
            and frames['tradable'].select('date', 'tradable').rows() == [(day, True)]
            and pos.height and pos.null_count().sum_horizontal().item() == 0
            and set(pos['asset']) == {'MXI'} and pos['date'].max() < day
            and set(pos['is_fiz']) == {0, 1}
            and pos.unique(['date', 'is_fiz']).height == pos.height
            and pos.group_by('date').len()['len'].min() == 2):
        raise ValueError('Incomplete MXI positions or invalid session')
    return hashlib.sha256(raw).hexdigest()


def main():
    if len(sys.argv) != 1:
        raise SystemExit('No date overrides allowed')
    os.umask(0o077)
    base = Path('/data/moex/transition')
    root = base / 'mxi-forward-shadow-v1'
    data = base.parent / 'mxi-native'
    now = datetime.now(MSK)
    if not window(now):
        print('outside_decision_window_no_backfill')
        return
    from session_shadow import decision_at
    journal = root / 'outputs/mxi-forward-v1'
    today = now.date()
    pointer = verify(data, now)
    if (root / 'F:/moex-data/reports/mxi-forward-input').resolve() != data / 'reports/mxi-forward-input':
        raise ValueError('Wrong journal input')
    if not (journal / 'start.json').is_file():
        raise ValueError('Missing frozen journal')
    if not (journal / 'decisions' / f'{today}.json').exists():
        subprocess.run([sys.executable, '-B', 'scripts/record_mxi_forward.py'], cwd=root,
                       stdout=subprocess.DEVNULL, check=True, timeout=180)
    audit = decision_at(data, journal, today)
    if audit['pointer'] != pointer or verify(data, now) != pointer:
        raise ValueError('Delivery changed')
    print(today, audit['decision'], 'verified shadow only')


if __name__ == '__main__':
    main()
