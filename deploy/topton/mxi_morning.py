"""Separate TOPTON MXI observations only. Never run the signal or use the Windows inbox."""
from datetime import timedelta
import os
from pathlib import Path
import tempfile

import polars as pl

from moexutils import lake, mxi_monitor as m
if __package__:
    from moexutils import mxi_extension as x
else:
    import mxi_extension as x

BASE = Path('/data/moex/mxi-native')
RFUD = 'https://iss.moex.com/iss/history/engines/futures/markets/forts/boards/RFUD/securities.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def evidence(payload, day):
    cursor, = m.block(payload, 'history.cursor')
    rows = m.block(payload, 'history')
    require(cursor['INDEX'] == 0 and cursor['PAGESIZE'] > 0 and
            len(rows) == min(cursor['TOTAL'], cursor['PAGESIZE']), 'Incomplete RFUD page')
    require(all(r['TRADEDATE'] == str(day) and r['BOARDID'] == 'RFUD' and r['SECID']
                for r in rows), 'Wrong RFUD response')
    return bool(rows)


def rfud(cache, day, expected):
    folder = cache/str(day)
    if not folder.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            stage = Path(tmp)/'raw'
            stage.mkdir()
            response, _ = x.get(RFUD, {'date': str(day), 'history.columns': 'TRADEDATE,BOARDID,SECID'}, stage)
            if evidence(response.json(), day) != expected:
                stage.rename(Path(tmp).with_suffix('.conflict'))
                raise ValueError(f'RFUD disagrees with calendar on {day}')
            stage.rename(folder)
    raw = folder/'response.bin'
    http = m.load(folder/'http.json')
    request = m.load(folder/'request.json')
    require(request['params']['date'] == str(day) and request['url'] == RFUD
            and http['status'] == 200 and http['response_sha256'] == m.sha(raw)
            and evidence(m.load(raw), day) == expected, 'Invalid cached RFUD evidence')
    return http['response_sha256']


def checked_calendar(day, cache, folder):
    dates = x.calendar(day)
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        sid = int(con.execute("SELECT max(snapshot_id) FROM ducklake_snapshots('lake')").fetchone()[0])
        days = [r[0] for r in con.execute(f"SELECT DISTINCT date FROM lake.futures AT (VERSION => {sid}) "
                "WHERE BOARDID='RFUD' AND date>=? AND date<? ORDER BY date", [m.CALENDAR_START, day]).fetchall()]
    require(days and days == [d for d in dates if d <= days[-1]], 'Historical RFUD mismatch')
    cache.mkdir(parents=True, exist_ok=True)
    extra = {}
    for step in range(1, (day-days[-1]).days):
        when = days[-1]+timedelta(days=step)
        extra[str(when)] = rfud(cache, when, when in dates)
    m.save(folder/'calendar-proof.json', dict(snapshot=sid, through=str(days[-1]), rfud=extra), True)
    return dates, sid


def valid_positions(frame, dates):
    require(frame.columns == m.COLS and frame.height and set(frame['asset']) == {'MXI'}
            and frame.null_count().sum_horizontal().item() == 0
            and set(frame['is_fiz']) == {0, 1}
            and frame.unique(['date', 'is_fiz']).height == frame.height
            and frame.group_by('date').len()['len'].min() == 2
            and frame['date'].max() == dates[-2], 'Incomplete MXI groups or stale last date')


def window(local):
    if local.hour == 9:
        if local.minute <= 5:
            return 'positions'
        if 30 <= local.minute <= 35:
            return 'delivery'
        if 40 <= local.minute <= 45:
            return 'verify'
    return None


def verify(target, folder, day):
    pointer = m.load(target/'latest.json')
    status = m.load(target/'status.json')
    require(pointer == m.load(folder/'pointer.json') and pointer['session_date'] == str(day)
            and status == m.load(folder/'status.json') and status['published_ready'] is True
            and status['session_date'] == str(day), 'No verified release today')
    ready = m.stamp(pointer['available_at']).astimezone(m.MSK)
    require(ready.date() == day and window(ready) == 'delivery'
            and status['available_at'] == pointer['available_at'] and ready <= m.now(), 'Missed publication')
    hashes = m.load(folder/'manifest.json')['artifacts']
    for file in ('pointer.json', 'status.json', 'lineage.json'):
        require(m.sha(folder/file) == hashes[file], 'Invalid MXI manifest')
    for name in ('positions', 'calendar', 'tradable'):
        path = folder/(name+'.parquet')
        require(pointer[name]['available_at'] == pointer['available_at'] and pointer[name]['path'] == str(path)
                and m.sha(path) == hashes[path.name] == pointer[name]['sha256'], 'Bad MXI artifact')
    dates = x.calendar(day)
    require(pl.read_parquet(folder/'calendar.parquet')['date'].to_list() == dates
            and pl.read_parquet(folder/'tradable.parquet').rows() == [(day, True)], 'Wrong session')
    valid_positions(pl.read_parquet(folder/'positions.parquet'), dates)


def tick(base):
    local = m.now().astimezone(m.MSK)
    day, phase = local.date(), window(local)
    if not phase or not x.FIRST <= day <= x.LAST or day not in x.calendar(day):
        print('Outside reviewed session or window; no publication')
        return
    root = base/'observations/mxi-20261024'
    target = base/'reports/mxi-forward-input'
    target.mkdir(parents=True, exist_ok=True)
    source = root/'extension-20270226/positions'/str(day)
    delivery = root/'deliveries'/str(day)
    if phase == 'verify':
        verify(target, delivery, day)
        proof = target/'verified'/f'{day}.json'
        proof.parent.mkdir(exist_ok=True)
        digest = m.sha(target/'latest.json')
        if proof.exists():
            require(m.load(proof)['pointer_sha256'] == digest, 'Previously verified pointer changed')
        else:
            m.save(proof, dict(session_date=str(day), checked_at=m.now().isoformat(),
                               pointer_sha256=digest, source='TOPTON ISS',
                               manifest_sha256=m.sha(delivery/'manifest.json')), True)
        print(day, 'verified', digest)
        return
    morning = phase == 'positions'
    folder = source if morning else delivery
    if folder.exists():
        if morning:
            require(m.load(source/'status.json')['status'] == 'ready', 'Previous attempt incomplete')
        else:
            verify(target, delivery, day)
        return
    folder.mkdir(parents=True)
    status = dict(session_date=str(day), checked_at=m.now().isoformat(), published_ready=False, status='blocked')
    try:
        if morning:
            status.update(x.positions(source, day))
            valid_positions(pl.read_parquet(source/'positions.parquet'), x.calendar(day))
        else:
            observed = m.stamp(m.load(source/'status.json')['observed_at']).astimezone(m.MSK)
            require(observed.date() == day and window(observed) == 'positions', 'Wrong positions window')
            require(m.sha(source/'positions.parquet') == m.load(source/'manifest.json')['artifacts']['positions.parquet'],
                    'Damaged morning file')
            valid_positions(pl.read_parquet(source/'positions.parquet'), x.calendar(day))
            pointer = x.build(folder, source, day,
                              calendar_check=lambda d: checked_calendar(d, base/'rfud', folder))
            status.update(available_at=pointer['available_at'], published_ready=True)
        status['status'] = 'ready'
    except Exception as exc:
        status['reason'] = str(exc)
        raise
    finally:
        m.save(folder/'status.json', status, True)
        m.manifest(folder)
        if not morning:
            m.save(target/'status.json', status)
    if not morning:
        m.save(target/'latest.json', pointer)
        verify(target, delivery, day)
    print(day, phase, status['status'])


if __name__ == '__main__':
    import fcntl
    os.umask(0o077)
    require(BASE.resolve() == BASE and not BASE.stat().st_mode & 0o077
            and os.environ.get('MOEX_PG_HOST') == '/data/moex/market/socket'
            and os.environ.get('MOEX_NO_NOTIFY') == '1', 'Outside TOPTON shadow')
    with (BASE/'collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tick(BASE)
