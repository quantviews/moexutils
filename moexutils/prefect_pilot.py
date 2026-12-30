"""Run a local export twice and compare its operational content with a direct run."""
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from moexutils.control_center import PROJECTS, read, sha


def evidence(folder):
    pointer = read(folder / 'latest.json')
    digest = pointer['sha256']
    if pointer['result_ref'] != f'result-{digest}.json' or len(digest) != 64:
        raise ValueError('Invalid release reference')
    path = folder / pointer['result_ref']
    if sha(path) != digest:
        raise ValueError('Invalid release hash')
    records = read(path)['records']
    if sorted(r['name'] for r in records) != sorted(PROJECTS):
        raise ValueError('Unexpected project list')
    if any(r['state'] == 'unknown' or 'scheduler_unavailable' in r['errors'] for r in records):
        raise ValueError('Incomplete collection')
    fields = ('project_id', 'state', 'input_version', 'last_available_period',
              'quality', 'missing_periods', 'dependencies', 'errors', 'artifacts')
    return digest, {r['name']: {k: r[k] for k in fields} for r in records}


def main():
    base = Path('F:/moex-data/reports/control-center/prefect-pilot')
    trial = base / uuid4().hex
    trial.mkdir(parents=True)
    os.environ.update(PREFECT_HOME=str(base / 'home'), PREFECT_SERVER_ANALYTICS_ENABLED='false',
                      PREFECT_API_URL='', PREFECT_SERVER_EPHEMERAL_ENABLED='true')
    from prefect.settings import get_current_settings
    if get_current_settings().api.url:
        raise RuntimeError('Pilot requires a local ephemeral backend')
    from prefect.server.api.server import SubprocessASGIServer
    from prefect.events.worker import EventsWorker
    from prefect.settings import PREFECT_API_URL, temporary_settings
    server = SubprocessASGIServer()
    server.start(timeout=90)
    try:
        with temporary_settings(updates={PREFECT_API_URL: server.api_url}):
            try:
                compare(trial)
            finally:
                EventsWorker.drain_all()
    finally:
        server.stop()


def compare(trial):
    from moexutils.prefect_flows import operational_export
    from prefect.client.orchestration import get_client
    finance = os.environ.get('MOEX_FINANCE_ROOT') or str(Path(__file__).resolve().parents[2])
    subprocess.run([sys.executable, '-m', 'moexutils.control_center', '--finance-root', finance,
                    '--output', str(trial/'direct')],
                   check=True, timeout=600)
    reference, expected = evidence(trial/'direct')
    runs = []
    for index in (1, 2):
        folder = trial / f'flow-{index}'
        state = operational_export(str(folder), 'F:/Dropbox/marcel/infrastructure/inventory',
                                   finance, 'F:/Dropbox/marcel/research-program-2027',
                                   'F:/moex-data', 'F:/data/rl/portfolio', return_state=True)
        state.result()
        with get_client(sync_client=True) as client:
            saved = client.read_flow_run(state.state_details.flow_run_id)
            if not saved.state.is_completed():
                raise RuntimeError('Prefect did not persist completion')
        digest, actual = evidence(folder)
        differences = [name for name in PROJECTS if expected[name] != actual[name]]
        runs.append(dict(id=str(state.state_details.flow_run_id), state=state.name,
                         digest=digest, differences=differences))
        (trial/'comparison.json').write_text(json.dumps(dict(reference=reference, runs=runs), indent=2))
        if differences or not state.is_completed():
            raise RuntimeError(f'Check pilot results in {trial}')
    print(trial, runs)


if __name__ == '__main__':
    main()
