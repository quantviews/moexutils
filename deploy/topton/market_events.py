"""Only closed, confirmed shadow editions may enqueue a Prefect deployment."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

try:
    from . import market_dag as dag
except ImportError:
    import market_dag as dag

HERE = Path(__file__).resolve().parent
DEPLOYMENT = 'moex-market-shadow-dag/topton-events'
API = 'http://127.0.0.1:14201/api'
CAL = Path('mxi-native/observations/mxi-20261024/deliveries')


def closed(day, period, dates, folder, load_dates):
    # On a non-session day (typically Saturday) there is no MXI release.
    previous = max(d for d in dates if d < day)
    dag.require(previous.isoformat() == period)
    if day not in dates:
        return True
    if not (folder/'status.json').exists():
        return False
    status = dag.read(folder/'status.json')
    if status.get('published_ready') is not True:
        return False
    ref = dag.read(folder/'pointer.json')
    path = folder/'calendar.parquet'
    dag.require(ref['session_date'] == status['session_date'] == day.isoformat()
                and ref['calendar_complete_through'] == day.isoformat()
                and hashlib.sha256(path.read_bytes()).hexdigest() == ref['calendar']['sha256']
                and load_dates(path) == dates)
    return True


def edition(now, calendar, load_dates):
    day = now.astimezone(dag.MSK).date()
    # Ignore holidays without a new overnight refresh, and early wake-ups.
    ref = dag.read(dag.OPS/'refresh.json')
    if datetime.fromisoformat(ref['verified_at']).astimezone(dag.MSK).date() != day:
        return None
    if (dag.OPS/'refresh.pending').exists() or (dag.OPS.parent/'transition/pending-shadow.json').exists():
        return None
    period = ref['periods']['stocks_adjusted']
    stamp = dag.backup(dag.market(period, day.isoformat()))
    dates = calendar(day)
    if not closed(day, period, dates, dag.OPS.parent/CAL/day.isoformat(), load_dates):
        return None
    # Backup retries and repeated MXI checks cannot create another edition.
    return dict(session=stamp['session'], period=period, version=stamp['version'],
                fingerprint=stamp['fingerprint'])


def api(path, body=None):
    req = urllib.request.Request(API + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=15) as result:
        return json.load(result)


def submit(params):
    deployment = api('/deployments/name/' + DEPLOYMENT)
    dag.require(deployment['work_pool_name'] == 'moex-topton' and not deployment['paused']
                and not deployment['schedules'] and deployment['entrypoint'] == 'event_flow.py:cycle'
                and deployment['path'] == str(HERE))
    key = 'moex-shadow-v1-' + hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()
    result = api('/deployments/' + deployment['id'] + '/create_flow_run',
                 dict(parameters=params, idempotency_key=key))
    dag.require(result['parameters'] == params and result['deployment_id'] == deployment['id'])
    print('Prefect', result['id'], result['state_type'])
    dag.require(result['state_type'] not in {'FAILED', 'CRASHED', 'CANCELLED'})


if __name__ == '__main__':
    sys.path.insert(0, str(dag.OPS.parent/'transition/mxi'))
    from mxi_extension import calendar
    import polars as pl
    params = edition(datetime.now(dag.MSK), calendar,
                     lambda p: pl.read_parquet(p)['date'].to_list())
    if sys.argv[1:] == ['--verify']:
        dag.require(params is not None)
        print(json.dumps(params))
    elif not sys.argv[1:] and params:
        submit(params)
    elif not sys.argv[1:]:
        print('Waiting for current market and calendar')
    else:
        raise ValueError('Invalid event command')
