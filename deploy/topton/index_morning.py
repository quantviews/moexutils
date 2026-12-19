"""Bounded SNDX refresh and local read-only Intelligence Monitor acceptance."""
from datetime import datetime, time, timedelta
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from zoneinfo import ZoneInfo

MSK = ZoneInfo('Europe/Moscow')
BASE = Path.home()/'moex-trial'
DATA = BASE/'run36163/data'
MONITOR = Path.home()/'.local/share/intelligence-monitor/server-active'
DB = 'moex_run36163'
TICKERS = ('IMOEX', 'RGBITR')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def expected_dates(day, trading_day):
    dates = []
    for _ in range(21):
        prev = trading_day(day-timedelta(days=1))
        require(prev < day, 'Invalid consumer calendar')
        dates.append(prev)
        day = prev
    return dates[::-1]


def verify(con, dates, monitor, now):
    snapshot, stamp = con.execute("SELECT snapshot_id,snapshot_time FROM ducklake_snapshots('lake') "
                                  "ORDER BY 1 DESC LIMIT 1").fetchone()
    rows = con.execute(f"""SELECT ticker,date,close FROM lake.indexes AT (VERSION => {int(snapshot)})
                         WHERE BOARDID='SNDX' AND ticker IN ('IMOEX','RGBITR') AND date>=?
                         ORDER BY ticker,date""", [dates[0]]).fetchall()
    require([(t, d) for t, d, _ in rows] == [(t, d) for t in TICKERS for d in dates]
            and all(v is not None and math.isfinite(v) and v > 0 for _, _, v in rows),
            'Missing, duplicate, invalid or unexpected SNDX close')
    issues = {}
    signals = monitor.market_inputs(now.date(), issues)
    ready, _, quality = monitor.assess('markets', now, signals, issues)
    require(not issues and quality['status'] == 'complete' and set(ready) == set(TICKERS)
            and all(row['period'] == str(dates[-1]) and row['snapshot'] == snapshot
                    and row['vintage_id'] == f'{DB}/snapshot/{snapshot}' for row in ready.values()),
            'Consumer did not confirm both closes at the selected snapshot')
    return dict(snapshot=snapshot, snapshot_at=stamp.astimezone(MSK).isoformat(),
                markets=quality['status'], complete=len(ready), expected=len(TICKERS),
                rows=len(rows), period=str(dates[-1]))


def save(path, doc):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        json.dump(doc, f, sort_keys=True)
    os.replace(f.name, path)


def main():
    import fcntl
    os.umask(0o077)
    require(Path.cwd() == BASE/'index-morning' and DATA.parent.resolve() == DATA.parent
            and DATA.resolve(strict=True) in (DATA, Path('/data/moex/trial/run36163/data'))
            and not (DATA/'lake').is_symlink(), 'Wrong deployment')
    for key in list(os.environ):
        if key.startswith(('PG', 'MOEX_')):
            del os.environ[key]
    os.environ.update(MOEX_DATA_ROOT=str(DATA), MOEX_PG_HOST=str(BASE/'socket'),
                      MOEX_PG_PORT='55432', MOEX_PG_DATABASE=DB, MOEX_PG_USER=Path.home().name,
                      MOEX_NO_NOTIFY='1', PGPASSFILE=str(BASE/'run36163/peer.pgpass'),
                      REQUESTS_CA_BUNDLE=str(BASE/'moex.pem'))
    sys.path[:0] = [str(Path.cwd()), str(BASE/'run36163/finance/moexutils'), str(MONITOR.resolve(strict=True))]
    import stocks
    from moexutils import lake, iss
    from processing import server_views as monitor
    from processing.view_quality import trading_day

    root = Path.cwd()/'reports'
    root.mkdir(exist_ok=True)
    with (root/'index.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = datetime.now(MSK)
        report = dict(started_at=start.isoformat(), catalog=DB, state='failed')
        latest = root/'latest.json'
        try:
            dates = expected_dates(start.date(), trading_day)
            report['required'] = str(dates[-1])
            require(lake.PG_DATABASE == DB and Path(lake.DATA_ROOT) == DATA
                    and Path(lake.PG_HOST) == BASE/'socket' and str(lake.PG_PORT) == '55432',
                    'Unexpected DuckLake connection')
            with lake.session(read_only=True, initialize_if_missing=False) as con:
                before = con.execute("SELECT max(snapshot_id) FROM ducklake_snapshots('lake')").fetchone()[0]
                require(before >= 36189 and con.execute("SELECT count(*) FROM lake.indexes").fetchone()[0],
                        'Unexpected index database')
            old = json.loads(latest.read_bytes()) if latest.exists() else {}
            reuse = (old.get('state') == 'verified' and old.get('snapshot') == before
                     and old.get('required') == str(dates[-1]) and old['started_at'][:10] == str(start.date()))
            report.update(before=before, reused=reuse, written=0)
            if not reuse:
                with iss._IssSession(timeout=(8, 25), retries=1) as session:
                    report['written'] = stocks.update_indexes(TICKERS, session=session, closed_dates=dates)
            with lake.session(read_only=True, initialize_if_missing=False) as con:
                report.update(verify(con, dates, monitor, datetime.now(MSK)))
            report['state'] = 'verified'
        except Exception as exc:
            report['error'] = type(exc).__name__
            raise
        finally:
            end = datetime.now(MSK)
            report.update(finished_at=end.isoformat(), verified_by_0730=report['state'] == 'verified'
                          and end.date() == start.date() and end.time() < time(7, 30))
            save(root/start.strftime('%Y%m%dT%H%M%S%f.json'), report)
            save(latest, report)
            print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
