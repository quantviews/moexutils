"""Manual one-shot trial for a verified private copy on TOPTON."""
import json
import os
from pathlib import Path
import subprocess
import sys

from prefect import flow, get_run_logger

BASE = Path.home() / 'moex-trial'
RUN = BASE / 'run36163'
PROJECT = RUN / 'finance/moexutils'
BIN = BASE / 'pg/usr/lib/postgresql/17/bin'


def environment():
    env = {k: v for k, v in os.environ.items() if not k.startswith(('PG', 'MOEX_', 'PYTHONPATH'))}
    env.update(TZ='Europe/Moscow', MOEX_NO_NOTIFY='1', MOEX_PG_BIN=str(BIN),
               LD_LIBRARY_PATH=str(BASE/'pg/usr/lib/x86_64-linux-gnu'),
               MOEX_DATA_ROOT=str(RUN/'data'), MOEX_PG_HOST=str(BASE/'socket'),
               MOEX_PG_PORT='55432', MOEX_PG_USER=Path.home().name, MOEX_PG_DATABASE='moex_run36163',
               PGPASSFILE=str(RUN/'peer.pgpass'), REQUESTS_CA_BUNDLE=str(BASE/'moex.pem'))
    return env


def compare(expected, actual):
    if expected['duckdb'] != actual['duckdb'] or expected['tables'].keys() != actual['tables'].keys():
        raise ValueError('Different DuckDB or table inventory')
    changed = [key for key, value in expected['tables'].items() if actual['tables'][key] != value]
    timestamps = [key for key in changed if key in expected['market']
                  and expected['market'][key] == actual['market'][key]]
    return dict(changed=changed, observed_only=timestamps,
                unexplained=sorted(set(changed)-set(timestamps)-{'quality_log', 'update_runs'}),
                same_checks=expected['findings'] == actual['findings'])


def inspect(stage):
    path = RUN/(stage+'.json')
    subprocess.run([sys.executable, str(BASE/'compare_lake.py'), str(path)], cwd=PROJECT,
                   env=environment(), capture_output=True, check=True, timeout=300)
    return json.loads(path.read_bytes())


@flow(name='moex-topton-trial', retries=0, persist_result=False)
def trial():
    log = get_run_logger()
    if (not (RUN/'verified').is_file() or RUN.resolve() != RUN
            or (RUN/'data').resolve() not in (RUN/'data', Path('/data/moex/trial/run36163/data'))
            or not (RUN/'data/lake').is_dir() or (RUN/'data/lake').is_symlink()):
        raise RuntimeError('Missing isolated trial')
    env = environment()
    query = [str(BIN/'psql'), '-X', '-At', '-h', env['MOEX_PG_HOST'], '-p', '55432', '-d', 'moex_run36163',
             '-c', "select value from ducklake_metadata where key='data_path'"]
    if subprocess.check_output(query, env=env, text=True, timeout=15).strip() != str(RUN/'data/lake') + '/':
        raise RuntimeError('Unexpected data root')
    reference = json.loads((BASE/'windows.json').read_bytes())
    before = inspect('before')
    if reference != before or before['version'] != 36163:
        raise RuntimeError('Source mismatch. Inspect before.json')
    log.info('Verified %d tables and %d snapshots', len(before['tables']), len(before['snapshots']))
    with (RUN/'update.log').open('xb') as private:
        proc = subprocess.run([sys.executable, '-u', 'update_data.py'], cwd=PROJECT, env=env, stdout=private,
                              stderr=subprocess.STDOUT, timeout=1500)
    if proc.returncode:
        raise RuntimeError('Update failed. Inspect private update.log')
    after = inspect('after')
    result = compare(json.loads((BASE/'windows-post.json').read_bytes()), after)
    result['version'] = after['version']
    result['pins_preserved'] = before['pins'] == after['pins']
    (RUN/'comparison.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    log.info('Tables requiring review: %s', result['unexplained'])
    if (not result['pins_preserved'] or after['tables']['update_runs'][0] != before['tables']['update_runs'][0]+1
            or not any((RUN/'data/backups/catalog').glob('*.dump'))):
        raise RuntimeError('Run or backup incomplete')
    return result
