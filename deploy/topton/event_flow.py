"""An unscheduled deployment on the existing TOPTON process worker."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from prefect import flow

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import market_dag as dag  # noqa: E402  (deployment path above)


@flow(name='moex-market-shadow-dag', persist_result=False, retries=0)
def cycle(session: str, period: str, version: int, fingerprint: str):
    os.umask(0o077)
    dag.ROOT = HERE
    os.environ['SHADOW_BASELINE'] = str(HERE/'baseline')
    dag.require(not (dag.OPS.parent/'market/data/nightly-writer').exists())
    with (dag.OPS/'backup.lock').open('r') as lock, (HERE/'dag.lock').open('a') as exclusive:
        fcntl.flock(exclusive, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        checked = subprocess.check_output(['bash', str(HERE/'event-ready.sh'), '--verify'],
                                          timeout=90, stderr=subprocess.DEVNULL)
        dag.require(json.loads(checked) == dict(session=session, period=period,
                                             version=version, fingerprint=fingerprint))
        dag.stages(period, session)
