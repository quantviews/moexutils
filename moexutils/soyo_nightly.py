"""Nightly migration rehearsal. Only rehearse is deployed before cutover."""
import os
import re

from prefect import flow, get_run_logger, task

from moexutils.control_center import log_runs
from moexutils.soyo_worker import API, BASE, POOL, ROOT

LOG = ROOT / 'logs/update.log'
STAGES = {
    'MOEX и рынки': ('1', '1b', '1c', '1d', '1e', '1f', '1g'),
    'Корпоративные действия и пересчёт': ('2', '2b'),
    'Контроль качества': ('3',),
    'Обслуживание': ('4',),
    'Резервная копия': ('5',),
}


def evidence(text):
    attempt, _, _ = log_runs(text)
    if not attempt or attempt['status'] != 'success':
        raise RuntimeError('No successful latest nightly run')
    body = text.rsplit('===== start ', 1)[-1].split('===== exit ', 1)[0]
    markers = re.findall(r'^=== (\d+[a-z]?)\. (.*)$', body, re.M)
    if any('пропуск' in title for _, title in markers):
        raise RuntimeError('Skipped stage')
    return attempt['started_at'], tuple(code for code, _ in markers)


@task(persist_result=False)
def inspect_inputs():
    from moexutils import lake
    for name in ('scheduled_update.cmd', 'update_data.bat', 'update_data.py',
                 'metadata/splits.csv', 'metadata/renames.csv'):
        if not (ROOT / name).stat().st_size:
            raise RuntimeError('Empty nightly input')
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        version = con.execute("SELECT max(snapshot_id) FROM ducklake_snapshots('lake')").fetchone()[0]
        if version is None:
            raise RuntimeError('Missing snapshot')
    get_run_logger().info('DuckLake snapshot %s', version)


@task(persist_result=False)
def verify_stage(markers, required):
    if markers[:len(required)] != required:
        raise RuntimeError('Missing or unordered stage marker')
    return markers[len(required):]


def verify_log():
    stamp, markers = evidence(LOG.read_text(encoding='utf-8-sig', errors='replace'))
    get_run_logger().info('Проверка журнала запуска %s', stamp)
    for name, required in STAGES.items():
        markers = verify_stage.with_options(name='Журнал · ' + name)(markers, required)
    if markers:
        raise RuntimeError('Unexpected stages')
    return stamp


@flow(name='moex-nightly-check', flow_run_name='MOEX · проверка без обновления',
      retries=0, persist_result=False)
def rehearse():
    inspect_inputs()
    return verify_log()


def submit():
    from prefect.client.orchestration import get_client
    from prefect.exceptions import ObjectNotFound
    entry = 'moexutils/soyo_nightly.py:rehearse'
    with get_client(sync_client=True) as client:
        try:
            d = client.read_deployment_by_name('moex-nightly-check/windows-manual')
        except ObjectNotFound:
            d = client.read_deployment(client.create_deployment(
                flow_id=client.create_flow(rehearse), name='windows-manual',
                work_pool_name=POOL, path=str(ROOT), entrypoint=entry,
                job_variables={'working_dir': str(ROOT)}, schedules=[], concurrency_limit=1))
        if d.schedules or d.work_pool_name != POOL or d.entrypoint != entry or d.path != str(ROOT):
            raise RuntimeError('Unexpected rehearsal configuration')
        print(client.create_flow_run_from_deployment(d.id).id)


if __name__ == '__main__':
    os.environ.update(PREFECT_API_URL=API, PREFECT_HOME=str(BASE/'prefect'),
                      PREFECT_SERVER_EPHEMERAL_ENABLED='false', NO_PROXY='localhost,127.0.0.1')
    # Prefect reads configuration at import time.
    from prefect.settings import PREFECT_API_URL, temporary_settings
    with temporary_settings(updates={PREFECT_API_URL: API}):
        submit()
