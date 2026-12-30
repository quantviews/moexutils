"""Unscheduled Prefect checks. Outputs stay on the worker, no publication."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from prefect import flow
from prefect.runtime import flow_run

JOBS = ('dividends-adjust', 'vectorbt-replay', 'mxi-report', 'portfolio-preview')


def run_job(job, finance, data, out):
    if job not in JOBS:
        raise ValueError('Unknown financial trial')
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONUTF8='1', MOEX_DATA_ROOT=str(data), MOEX_NO_NOTIFY='1')

    def execute(cwd, *args):
        with (out/'run.log').open('xb') as log:
            code = subprocess.run([sys.executable, *args], cwd=cwd, env=env, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=900).returncode
        if code:
            raise RuntimeError(f'{job} exited with {code}. Inspect private run.log')

    if job == 'dividends-adjust':
        source = finance/'dividends'
        shutil.copytree(source/'data/raw', out/'data/raw')
        shutil.copytree(source/'metadata', out/'metadata')
        for script in ('adjust_splits.py', 'official_dividends.py'):
            shutil.copyfile(source/script, out/script)
        execute(out, 'adjust_splits.py')

        def hashes(folder):
            return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob('*.csv')}

        previous, current = hashes(source/'data'), hashes(out/'data')
        changed = sorted(k for k in previous.keys() | current.keys() if previous.get(k) != current.get(k))
        # Git checkouts on Windows may use CRLF. Preserve raw hashes for both sides.
        diff = [k for k in changed if k not in previous or k not in current
                or (source/'data'/k).read_text('utf-8-sig') != (out/'data'/k).read_text('utf-8-sig')]
        result = dict(files=len(current), differences=diff, hashes=current, original_hashes=previous,
                      formatting_only=len(changed)-len(diff))
        if not current or diff:
            (out/'comparison.json').write_text(json.dumps(result), encoding='utf8')
            raise RuntimeError('Dividend projection differs. Inspect comparison.json')
    elif job == 'vectorbt-replay':
        project = finance/'vectorbt'
        audit = max((project/'outputs/history-audits').glob('*/audit.json'))
        candidate = json.loads(audit.read_bytes())['candidate']
        digest = candidate['archive_sha256']
        if not re.fullmatch('[a-f0-9]{64}', digest):
            raise ValueError('Invalid archive identifier')
        execute(project, 'scripts/revalidate.py', '--replay-archive', digest)
        result = dict(archive=digest, version=candidate['input_version'])
    elif job == 'mxi-report':
        project = Path(os.environ.get('FUTURES_ANALYTICS_ROOT', finance/'futures-analytics'))
        if not any((project/'outputs/mxi-paper-v2/targets').glob('*.json')):
            raise RuntimeError('Missing MXI journal')
        execute(project, 'scripts/build_mxi_today.py', '--output', str(out/'mxi.html'))
        result = dict(bytes=(out/'mxi.html').stat().st_size)
    else:
        portfolio = Path(os.environ['MOEX_PORTFOLIO_ROOT']) if 'MOEX_PORTFOLIO_ROOT' in env else data.parent/'data/rl/portfolio'
        cfg = json.loads((portfolio/'workspace-config.json').read_bytes())
        telegram = cfg.get('telegram', {})
        with tempfile.TemporaryDirectory(dir=out) as folder:
            root = Path(folder)
            (root/'workspace').mkdir()
            (root/'research').mkdir()
            (root/'workspace-config.json').write_text(json.dumps({'telegram': {'aliases': telegram.get('aliases')}}),
                                                       encoding='utf8')
            shutil.copyfile(portfolio/'workspace/workspace.json', root/'workspace/workspace.json')
            shutil.copyfile(portfolio/telegram.get('archive', 'research/telegram.json'), root/'research/telegram.json')
            execute(Path(os.environ.get('MOEX_ANALYTICS_ROOT', finance/'moex-analytics')), '-c',
                    'import sys; from moex_analytics.portfolio_watch import run; run(sys.argv[1], deliver=False)', folder)
            report = json.loads((root/'research/portfolio-watch/latest.json').read_bytes())
            if report['sent'] or report['mode'] != 'preview' or not report['market_date']:
                raise RuntimeError('Portfolio preview incomplete')
            result = dict(market_date=report['market_date'], health=report['health'], snapshot=report['source_snapshot_id'])
    (out/'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf8')


@flow(name='finance-trial', flow_run_name='Проверка · {job}', persist_result=False, retries=0)
def trial(job: str):
    data = Path(os.environ['MOEX_DATA_ROOT']).resolve(strict=True)
    finance = Path(os.environ.get('MOEX_FINANCE_ROOT', Path(__file__).resolve().parents[2])).resolve(strict=True)
    out = data/'reports/control-center/trials'/str(flow_run.id)
    run_job(job, finance, data, out)
    return job


def submit():
    from prefect.client.orchestration import get_client
    from prefect.exceptions import ObjectNotFound
    from moexutils.soyo_worker import POOL, ROOT
    entry = 'moexutils/finance_trials.py:trial'
    with get_client(sync_client=True) as client:
        for job in JOBS:
            try:
                d = client.read_deployment_by_name(f'finance-trial/{job}')
            except ObjectNotFound:
                d = client.read_deployment(client.create_deployment(
                    flow_id=client.create_flow(trial), name=job, parameters={'job': job},
                    work_pool_name=POOL, path=str(ROOT), entrypoint=entry,
                    job_variables={'working_dir': str(ROOT)}, schedules=[], concurrency_limit=1))
            if (d.schedules or d.work_pool_name != POOL or d.entrypoint != entry or d.path != str(ROOT)
                    or d.parameters != {'job': job}):
                raise RuntimeError('Unexpected trial configuration')
            print(job, client.create_flow_run_from_deployment(d.id).id, flush=True)


if __name__ == '__main__':
    from prefect.settings import PREFECT_API_URL, temporary_settings
    from moexutils.soyo_worker import API
    with temporary_settings(updates={PREFECT_API_URL: API}):
        submit()
