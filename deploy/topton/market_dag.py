"""One shadow cycle per explicit closed period. No timers or live publisher."""
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

OPS = Path('/data/moex/ops')
ROOT = Path.home() / 'vectorbt-shadow'
MSK = timezone(timedelta(hours=3))


def read(path):
    return json.loads(path.read_bytes())


def require(ok):
    if not ok:
        raise ValueError('Unverified shadow input or output')


def digest(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value) is not None


def market(period, day):
    ref = read(OPS/'refresh.json')
    require(date.fromisoformat(period) < date.fromisoformat(day))
    require(datetime.fromisoformat(ref['verified_at']).astimezone(MSK).date().isoformat() == day)
    require(not (OPS.parent/'transition/pending-shadow.json').exists())
    require(not (OPS/'refresh.pending').exists() and ref['status'] in {'ok', 'issues', 'success'})
    require(ref['periods'] == dict.fromkeys(('stocks_adjusted', 'indexes', 'bonds', 'futures'), period))
    require(digest(ref['fingerprint']) and type(ref['snapshot']) is int and ref['snapshot'] > 0)
    return dict(session=day, market=period, version=ref['snapshot'], fingerprint=ref['fingerprint'],
                review=bool(ref['issues'] or ref.get('recovery') or ref['status'] == 'issues'))


def backup(stamp):
    doc = read(OPS/'published.json')
    require(doc['version'] == stamp['version'] and doc['fingerprint'] == stamp['fingerprint'])
    require(digest(doc['snapshot']) and datetime.fromisoformat(doc['verified_at']) >=
            datetime.fromisoformat(read(OPS/'refresh.json')['verified_at']))
    ref = read(OPS/'refresh.json')
    if ref.get('recovery') and (ref['recovery'].get('automatic') or (OPS/'enable-bond-recovery').exists()
                                or (OPS/'bond-recovery.json').exists()):
        try:
            from .bond_recovery import activation_baseline, verified
        except ImportError:
            from bond_recovery import activation_baseline, verified
        require(activation_baseline(OPS, ref, doc) or verified(read(OPS/'bond-recovery.json'), ref, doc))
    return dict(stamp, backup=doc['snapshot'])


def launch(script):
    # Fixed shadow launchers only. Do not copy application logs into Prefect.
    result = subprocess.run(['bash', str(ROOT/script)], cwd=ROOT, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if result.returncode:
        raise RuntimeError('Shadow launcher failed. Check the producer flow.')
    key = result.stdout.strip().splitlines()[-1]
    require(digest(key))
    return key


def vector(stamp):
    state = ROOT/'engine/state'
    require(state.resolve() == (ROOT/'registry/state').resolve())
    key = launch('engine/scripts/shadow_topton.sh')
    entry = read(state/'receipts'/f"{stamp['session']}-{stamp['version']}.json")
    require(entry['archive'] == key)
    data = (state/key/'vectorbt.json').read_bytes()
    require(sha256(data).hexdigest() == entry['sha256'])
    meta = json.loads(data)['details']['revalidation']
    require(meta['archive'] == key and meta['source']['snapshot'] == stamp['version']
            and meta['source']['quotes'] == stamp['market'])
    return dict(stamp, archive=key)


def registry(stamp):
    key = launch('registry/scripts/registry_topton.sh')
    data = (ROOT/'registry/catalogues'/(key+'.json')).read_bytes()
    require(sha256(data).hexdigest() == key and json.loads(data)['vector_archive'] == stamp['archive'])
    pinned = backup(market(stamp['market'], stamp['session']))
    require(stamp == dict(pinned, archive=stamp['archive']))
    require(datetime.now(MSK).date().isoformat() == stamp['session'])
    return {k: stamp[k] for k in ('session', 'market', 'review', 'version')}


def stages(period, day):
    from prefect import task
    from prefect.artifacts import create_table_artifact
    from prefect.cache_policies import NO_CACHE

    def stage(fn):
        name = 'moex-' + fn.__name__
        return task(fn, name=name, task_run_name=name, cache_policy=NO_CACHE, persist_result=False, retries=0)

    # A failed prerequisite ends the flow without starting a dependent process.
    prev = stage(market).submit(period, day)
    for fn in (backup, vector, registry):
        prev.result()
        prev = stage(fn).submit(prev)
    proof = prev.result()
    create_table_artifact(key='moex-dag-v1', table=[dict(schema=1, **proof)])


def main(period):
    import fcntl
    from prefect import flow

    os.umask(0o077)
    require(bool(os.getenv('PREFECT_API_URL')) and not (OPS.parent/'market/data/nightly-writer').exists())
    day = datetime.now(MSK).date().isoformat()

    @flow(name='moex-market-shadow-dag', persist_result=False, retries=0)
    def cycle():
        stages(period, day)

    with (OPS/'backup.lock').open('r') as lock, (ROOT/'dag.lock').open('a') as exclusive:
        fcntl.flock(exclusive, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        cycle()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('period', type=date.fromisoformat)
    main(parser.parse_args().period.isoformat())
