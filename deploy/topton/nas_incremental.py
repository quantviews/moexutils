"""Incremental Windows MOEX backups. Publish only verified snapshots."""
import argparse
from datetime import datetime, timedelta, time
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

from deploy.topton.nas_full import inventory, snapshot
from deploy.topton.compare_lake import collect
from moexutils import lake, backup

ROOT = Path('F:/moex-data')
CONTROL = Path('reports/control-center')
REPO = r'\\192.168.1.40\data\backup\moex-data\restic-v1'


def expected_date(now):
    day = now.date()
    if now.time() < time(0, 30):
        day -= timedelta(days=1)
    while day.weekday() not in range(1, 6):
        day -= timedelta(days=1)
    return day


def stable(files):
    return {k: v for k, v in files.items() if not k.startswith('reports/control-center/')}


def run(home, repeat=False):
    if (Path(lake.DATA_ROOT) != ROOT or lake.PG_DATABASE != 'moex_lake'
            or lake.PG_HOST not in ('localhost', '127.0.0.1')
            or os.getenv('MOEX_READ_REPLICA') or os.getenv('MOEX_LAKE_CATALOG')):
        raise RuntimeError('Expected Windows production profile')
    exe = home / 'restic_0.20.0_windows_amd64.exe'
    env = {k: v for k, v in os.environ.items() if not k.startswith('RESTIC_')}
    env.update(RESTIC_REPOSITORY=REPO, RESTIC_PASSWORD_FILE=str(home / 'repo.key'))

    def restic(*args):
        p = subprocess.run([exe, '--json', *args], env=env, encoding='utf8',
                           errors='replace', capture_output=True)
        if p.returncode:
            raise RuntimeError(f'{args[0]} failed {p.returncode}: {p.stderr[-1500:]}')
        return p.stdout

    with lake.session(read_only=True, initialize_if_missing=False) as con:
        run_id, finished, status = con.execute(
            "select run_id,finished,status from lake.update_runs where mode='update' "
            "order by run_id desc limit 1").fetchone()
    if not finished or status not in ('ok', 'issues') or finished.date() < expected_date(datetime.now()):
        raise RuntimeError(f'No completed nightly update for expected day: {finished}, {status}')
    version = snapshot()
    tag = f"lake-{version}-{run_id:%Y%m%d%H%M%S}"
    existing = json.loads(restic('snapshots', '--tag', 'verified,' + tag))
    if existing and not repeat:
        logging.info('Already verified %s', tag)
        return
    token = 'attempt-' + uuid.uuid4().hex
    logging.info('Starting %s %s', tag, token)
    with tempfile.TemporaryDirectory(prefix='moex-stage-', dir=ROOT.parent) as temp:
        stage = Path(temp)
        before = inventory(ROOT)
        shutil.copytree(ROOT / CONTROL, stage / CONTROL)
        if inventory(ROOT / CONTROL) != inventory(stage / CONTROL):
            raise RuntimeError('Control Center changed during staging')
        dump = Path(backup.backup_catalog(temp, keep=0))
        dump.rename(stage / 'catalog.dump')
        meta = collect(version)
        (stage / 'expected.json').write_text(json.dumps(meta, sort_keys=True), encoding='utf8')
        (stage / 'revision.txt').write_bytes(subprocess.check_output(['git', 'rev-parse', 'HEAD']))
        result = restic('backup', '--group-by', 'host', '--read-concurrency', '4',
                        '--tag', 'pending,' + tag + ',' + token,
                        '--exclude', 'moex-data/reports/control-center', str(ROOT), temp)
        summary = json.loads(result.splitlines()[-1])
        if not summary.get('snapshot_id') or summary['total_files_processed'] != len(before) + 3:
            raise RuntimeError(f'Unexpected file count: {summary}, expected {len(before)+3}')
        if stable(before) != stable(inventory(ROOT)) or version != snapshot():
            raise RuntimeError('Source changed during backup')
        sid = summary['snapshot_id']
        restic('check')
        restic('tag', '--remove', 'pending', '--add', 'verified', sid)
        verified, = json.loads(restic('snapshots', '--tag', 'verified,' + token))
        receipt = dict(verified_at=datetime.now().astimezone().isoformat(),
                       snapshot=verified['id'], stage=stage.name, version=version,
                       run_id=run_id.isoformat(), files=summary['total_files_processed'],
                       added=summary['data_added'], bytes=summary['total_bytes_processed'],
                       expected_sha256=hashlib.sha256((stage/'expected.json').read_bytes()).hexdigest())
        (home / 'latest.tmp').write_text(json.dumps(receipt, indent=2), encoding='utf8')
        (home / 'latest.tmp').replace(home / 'latest.json')
        logging.info('Verified %s', receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat', action='store_true')
    args = parser.parse_args()
    home = Path(os.environ['LOCALAPPDATA'])/'Quantviews/MoexBackup'
    logging.basicConfig(filename=home/'backup.log', level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s', encoding='utf8')
    try:
        run(home, args.repeat)
    except Exception:
        logging.exception('Backup failed')
        raise
