"""Manual export to a run-specific local directory. Only status goes to SOYO."""
import subprocess
import sys

from prefect import flow
from prefect.runtime import flow_run

from moexutils.prefect_pilot import evidence
from moexutils.soyo_worker import BASE, ROOT


@flow(name='moex-export', retries=0, persist_result=False, log_prints=False)
def export():
    folder = BASE / 'runs' / str(flow_run.id)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'collector.log').open('ab') as log:
        result = subprocess.run([sys.executable, '-m', 'moexutils.control_center',
                                 '--output', str(folder)], cwd=ROOT, stdout=log,
                                stderr=subprocess.STDOUT, timeout=600)
    if result.returncode:
        raise RuntimeError('Export failed. See local collector.log')
    _, records = evidence(folder)
    if not records['moex-data']['input_version']:
        raise RuntimeError('Missing DuckLake snapshot')
    return len(records)
