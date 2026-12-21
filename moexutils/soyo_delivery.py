"""Event-driven owner feed with scheduled fallback. Run only on the dedicated Windows pool."""
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from prefect import flow
from prefect.runtime import flow_run
from prefect.artifacts import create_table_artifact

from moexutils.soyo_worker import ROOT

OUTPUT = Path(os.environ.get('MOEX_DATA_ROOT', 'F:/moex-data'))/'reports/control-center/financial-analytics'
LEGACY = 'Quantviews Financial Analytics delivery'
ENTRY = 'moexutils/soyo_delivery.py:deliver'
VERIFY = """import json,pathlib,subprocess,sys
base=pathlib.Path.home()/'control-center'
subprocess.run(['python3',str(base/'current/refresh.py'),'--only','financial_analytics'],check=True,timeout=60)
s=json.loads((base/'state/snapshot.json').read_bytes())['sources']['financial_analytics']
if s['state']!='connected' or len(s['rows'])!=6 or any(r['version']!=sys.argv[1] for r in s['rows']):
    raise RuntimeError('Release not accepted')
"""


def legacy_disabled():
    cmd = f"(Get-ScheduledTask -TaskName '{LEGACY}' -TaskPath '\\' -ErrorAction Stop).Settings.Enabled"
    return subprocess.check_output(['powershell.exe', '-NoProfile', '-NonInteractive',
                                    '-Command', cmd], text=True, timeout=30).strip() == 'False'


@flow(name='financial-delivery', flow_run_name='Financial Analytics · доставка',
      retries=0, persist_result=False, log_prints=False)
def deliver():
    # A queued run must not publish after rollback or replay a backlog.
    scheduled = flow_run.scheduled_start_time
    if scheduled and (datetime.now(timezone.utc) - scheduled).total_seconds() > 3500:
        raise RuntimeError('Expired delivery slot')
    if not legacy_disabled():
        raise RuntimeError('Windows delivery is still enabled')
    result = subprocess.run([sys.executable, str(ROOT/'scripts/publish_financial_control_center.py'),
                             '--output', str(OUTPUT)], cwd=ROOT, capture_output=True, timeout=300)
    if result.returncode:
        raise RuntimeError(f'Delivery failed with exit code {result.returncode}')
    receipt = json.loads(result.stdout)
    digest = receipt['sha256']
    if len(digest) != 64 or not all(c in '0123456789abcdef' for c in digest):
        raise ValueError('Bad release hash')
    subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                    '-o', 'StrictHostKeyChecking=yes', 'soyo', 'python3 - ' + digest],
                   input=VERIFY, text=True, check=True, capture_output=True, timeout=90)
    receipt.update(accepted_at=datetime.now(timezone.utc).isoformat(), run_id=str(flow_run.id))
    temp = OUTPUT / f'{flow_run.id}.tmp'
    temp.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    os.replace(temp, OUTPUT/'prefect-acceptance.json')
    # This is an observation of an accepted release. Never repeat a delivery on telemetry failure.
    try:
        create_table_artifact(key='moex-delivery-v1', table=[
            dict(schema=1, scope='delivery', release=digest, projects=6)])
    except Exception:
        import logging
        logging.getLogger(__name__).warning('SOYO accepted the release, Prefect receipt unavailable')
    return receipt['projects']
