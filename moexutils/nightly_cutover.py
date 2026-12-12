"""Offline migration template. No registered deployment."""
from datetime import datetime
import os
from pathlib import Path
import socket
import subprocess
import sys

from prefect import flow

from moexutils.soyo_nightly import LOG, ROOT, inspect_inputs, log_runs, verify_log
from moexutils.control_center import MSK


def guard_writer():
    if sys.platform != 'win32':
        # Manual handoff only. The operator creates the marker after disabling Windows.
        data = Path(os.environ['MOEX_DATA_ROOT']).resolve(strict=True)
        if (data/'nightly-writer').read_text('utf8').strip() != socket.gethostname():
            raise RuntimeError('No local writer handoff')
        return
    guard = ("$t=Get-ScheduledTask -TaskName 'MOEX data nightly' -TaskPath '\\' -ErrorAction Stop\n"
             "if ($t.Settings.Enabled -or $t.State -ne 'Disabled') {exit 1}")
    subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', guard],
                   timeout=30, check=True)


def run_update(log, root):
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists() and log.stat().st_size > 5_000_000:
        log.replace(log.with_suffix('.old.log'))
    with log.open('a', encoding='utf8') as stream:
        print('===== start', datetime.now(MSK).strftime('%d.%m.%Y %H:%M:%S'), file=stream, flush=True)
        rc = 1
        try:
            rc = subprocess.run([sys.executable, '-u', 'update_data.py'], cwd=root, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=1500,
                                env=dict(os.environ, MOEX_NO_NOTIFY='1', TZ='Europe/Moscow')).returncode
        finally:
            print('===== exit', max(1, rc) if rc else 0, datetime.now(MSK).strftime('%d.%m.%Y %H:%M:%S'),
                  file=stream)
    if rc:
        raise RuntimeError(f'Update failed ({rc})')


@flow(name='moex-nightly', retries=0, persist_result=False)
def nightly(execution_approved: bool = False):
    """Undeployed until cutover. Preserve the existing single-process writer."""
    if not execution_approved:
        raise RuntimeError('Cutover not approved')
    inspect_inputs()
    guard_writer()
    before = log_runs(LOG.read_text(encoding='utf-8-sig', errors='replace'))[0] if LOG.exists() else None
    run_update(LOG, ROOT)
    if verify_log() == (before or {}).get('started_at'):
        raise RuntimeError('No new log record')
