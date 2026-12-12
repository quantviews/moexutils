"""Offline migration template. No registered deployment."""
import subprocess

from prefect import flow

from moexutils.soyo_nightly import LOG, ROOT, inspect_inputs, log_runs, verify_log


@flow(name='moex-nightly', retries=0, persist_result=False)
def nightly(execution_approved: bool = False):
    """Undeployed until cutover. Preserve the existing single-process writer."""
    if not execution_approved:
        raise RuntimeError('Cutover not approved')
    inspect_inputs()
    guard = ("$t=Get-ScheduledTask -TaskName 'MOEX data nightly' -TaskPath '\\' -ErrorAction Stop\n"
             "if ($t.Settings.Enabled -or $t.State -ne 'Disabled') {exit 1}")
    subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', guard],
                   timeout=30, check=True)
    before = log_runs(LOG.read_text(encoding='utf-8-sig', errors='replace'))[0]
    subprocess.run(['cmd.exe', '/d', '/c', 'scheduled_update.cmd'], cwd=ROOT, check=True,
                   capture_output=True)
    if verify_log() == (before or {}).get('started_at'):
        raise RuntimeError('No new log record')
