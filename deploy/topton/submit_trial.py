"""Run from ~/moex-trial on TOPTON with its private Prefect tunnel open."""
from pathlib import Path

from prefect.client.orchestration import get_client
from prefect.exceptions import ObjectNotFound
from prefect.settings import PREFECT_API_URL, temporary_settings

from trial import RUN, trial

POOL = 'moex-topton'
ENTRY = 'trial.py:trial'


def main():
    if not (RUN/'verified').exists() or (RUN/'update.log').exists():
        raise RuntimeError('Expected a verified unused copy')
    root = str(Path(__file__).resolve().parent)
    with get_client(sync_client=True) as client:
        if not any(w.name == 'moex-topton-01' and w.status == 'ONLINE' for w in client.read_workers_for_work_pool(POOL)):
            raise RuntimeError('TOPTON unavailable')
        try:
            d = client.read_deployment_by_name('moex-topton-trial/manual')
        except ObjectNotFound:
            d = client.read_deployment(client.create_deployment(
                flow_id=client.create_flow(trial), name='manual', work_pool_name=POOL, path=root,
                entrypoint=ENTRY, job_variables={'working_dir': root}, schedules=[], concurrency_limit=1))
        if d.schedules or d.work_pool_name != POOL or d.entrypoint != ENTRY or d.path != root:
            raise RuntimeError('Unexpected deployment')
        print(client.create_flow_run_from_deployment(d.id).id)


if __name__ == '__main__':
    with temporary_settings(updates={PREFECT_API_URL: 'http://127.0.0.1:14201/api'}):
        main()
