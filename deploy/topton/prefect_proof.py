"""On a completed TOPTON delivery, verify the existing shadow release. Never publish market data."""
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile

if __package__:
    from .accept_shadow import verify
else:
    from accept_shadow import verify

ROOT = Path('/data/moex/transition')
STATE = Path.home()/'.local/state/moex-prefect-proof'


def read(path):
    return json.loads(path.read_bytes())


def gate(root):
    if (root/'pending-shadow.json').exists() or (root.parent/'ops/refresh.pending').exists():
        raise ValueError('Incomplete release')
    job = read(root/'delivered-shadow.json')
    receipt, = job['receipts']
    day, = job['inputs']['sessions']
    if (not re.fullmatch(r'sessions-[a-z0-9_]{8}', job['folder']) or date.fromisoformat(day).isoformat() != day
            or receipt['session'] != day or receipt['shadow_only'] is not True or receipt['projects'] != 6
            or not re.fullmatch('[a-f0-9]{64}', receipt['sha256'])):
        raise ValueError('Invalid event')
    return job


def check_release(root, digest):
    job = gate(root)
    receipt, = job['receipts']
    day = receipt['session']
    directory = root/job['folder']/day
    if digest != receipt['sha256']:
        raise ValueError('Changed event')
    pointer = read(directory/'latest.json')
    if pointer['result_ref'] != 'result-'+digest+'.json':
        raise ValueError('Changed event')
    raw = (directory/pointer['result_ref']).read_bytes()
    emitted, sha, audit = verify(pointer, raw)
    market, = (r for r in json.loads(raw)['records'] if r['name'] == 'moex-data')
    lake = market['details']['lake']
    period = market['last_available_period']
    lagging = [d['table'] for d in lake['datasets'] if not d.get('last') or d['last'] < period]
    proof = read(root/'delivery-audits'/day/(digest+'.json'))
    received = datetime.fromisoformat(receipt['received_at'])
    if (emitted != day or sha != digest or audit['snapshot'] != receipt['snapshot']
            or receipt['snapshot'] != job['inputs']['snapshot'] or proof['receipt'] != receipt
            or proof['snapshot'] != receipt['snapshot'] or proof['market_period'] != period
            or proof['qc'] != lake['latest_quality']['status'] or proof['lagging'] != lagging
            or proof['market_aligned'] is not (proof['expected_period'] == period)
            or proof['session'] != day or proof['production_approved'] is not False
            or not datetime.fromisoformat(pointer['generated_at']) <= received <= datetime.now(timezone.utc)):
        raise ValueError('Unconfirmed receipt')
    return dict(schema=1, release=digest, projects=6, scope='shadow', session=day,
                market=date.fromisoformat(proof['market_period']).isoformat(),
                aligned=proof['market_aligned'] is True, review=not proof['market_aligned'] or proof['qc'] != 'ok' or bool(lagging))


def consume(root, state, execute):
    import fcntl
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (state/'proof.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        digest = gate(root)['receipts'][0]['sha256']
        marker = state/(digest+'.json')
        if marker.exists():
            if read(marker)['release'] != digest:
                raise ValueError('Bad checkpoint')
            return 'already verified'
        run_id = execute(digest)
        with tempfile.NamedTemporaryFile(mode='w', dir=state, delete=False) as tmp:
            json.dump(dict(release=digest, run_id=run_id), tmp)
        os.replace(tmp.name, marker)
        return 'verified'


def main():
    if os.environ.get('PREFECT_API_URL') != 'http://127.0.0.1:14201/api':
        raise RuntimeError('Expected SOYO tunnel')
    from prefect import flow, task
    from prefect.artifacts import create_table_artifact
    from prefect.runtime import flow_run

    @task(name='Verify six projects and SOYO receipt', persist_result=False, retries=0)
    def validate(digest):
        try:
            return check_release(ROOT, digest)
        except Exception:
            raise ValueError('Release or receipt validation failed') from None

    @flow(name='moex-acceptance-shadow', persist_result=False, log_prints=False, retries=0)
    def run(digest):
        evidence = validate(digest)
        if gate(ROOT)['receipts'][0]['sha256'] != digest:
            raise ValueError('Newer event received')
        create_table_artifact(key='moex-shadow-v1', table=[evidence])
        return str(flow_run.id)

    os.umask(0o077)
    print(consume(ROOT, STATE, run))


if __name__ == '__main__':
    main()
