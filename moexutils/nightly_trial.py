"""Execute update_data.py against the disposable file catalog only."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import duckdb

from moexutils.control_center import MSK


def stamp():
    return datetime.now(MSK).strftime('%d.%m.%Y %H:%M:%S')


def run(root):
    root = root.resolve(strict=True)
    data = root/'data'
    project = root/'moexutils'
    cat = data/'catalog.ducklake'
    spec = json.loads((root/'copy.json').read_bytes())
    for path in (cat, data/'lake', project/'update_data.py', root/'dividends/data'):
        if path.resolve(strict=True) != path:
            raise ValueError('Unexpected rehearsal path')
    with duckdb.connect(str(cat), read_only=True) as db:
        location = db.execute("select value from ducklake_metadata where key='data_path'").fetchone()[0]
        if Path(location).resolve() != data/'lake':
            raise ValueError('Catalog points outside the rehearsal')
        if db.execute('select count(*) from ducklake_data_file where not path_is_relative').fetchone()[0]:
            raise ValueError('Absolute paths in rehearsal')
    dividends = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'dividends/data').glob('*.csv')}
    if not dividends or dividends != spec['dividends']:
        raise ValueError('Dividend checksum mismatch')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('MOEX_', 'PG', 'PYTHONPATH'))}
    env.update(MOEX_DATA_ROOT=str(data), MOEX_LAKE_CATALOG='ducklake:' + cat.as_posix(),
               MOEX_NO_NOTIFY='1', MOEX_PG_PORT='0', PYTHONUTF8='1')
    start = time.monotonic()
    with (root/'trial.log').open('x', encoding='utf8') as log:
        print('===== start', stamp(), file=log, flush=True)
        rc = subprocess.run([sys.executable, '-u', 'update_data.py', '--no-backup'], cwd=project, env=env,
                            stdout=log, stderr=subprocess.STDOUT, timeout=1500).returncode
        print('===== exit', rc, stamp(), file=log)
    # No pg_dump against the original server. Check a restored copy of this closed catalog.
    if Path(str(cat) + '.wal').exists():
        raise RuntimeError('Catalog not checkpointed')
    backup = root/'restored.ducklake'
    shutil.copyfile(cat, backup)
    with duckdb.connect() as db:
        path = backup.as_posix().replace("'", "''")
        db.execute(f"ATTACH 'ducklake:{path}' AS restored (READ_ONLY)")
        qc = db.execute('select status, finished from restored.update_runs order by run_id desc limit 1').fetchone()
        counts = {t: db.execute(f'select count(*) from restored.{t}').fetchone()[0]
                  for t in ('bonds', 'stocks_adjusted', 'futures', 'update_runs')}
        if counts['update_runs'] <= spec['counts']['update_runs'] or qc[0] == 'error':
            rc = 1
    result = dict(exit_code=rc, source_snapshot=spec['source_snapshot'], seconds=int(time.monotonic()-start),
                  quality=qc[0], checked_at=str(qc[1]), restored_counts=counts)
    (root/'trial.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(result)
    return rc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    sys.exit(run(parser.parse_args().target))
