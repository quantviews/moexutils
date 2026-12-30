"""Windows process worker for the SOYO loopback server. No scheduled runs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('F:/moex-data/reports/control-center/windows-worker')
POOL = 'moex-windows'
API = 'http://127.0.0.1:14201/api'
NAME = 'moex-export/windows-manual'


def supervise():
    # Task Scheduler can terminate only the parent. Keep the kernel handle until
    # process exit so a stopped task never leaves a second worker or SSH listener.
    import win32job
    from uuid import uuid4
    job = win32job.CreateJobObject(None, str(uuid4()))
    limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
    limits['BasicLimitInformation']['LimitFlags'] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
    win32job.AssignProcessToJobObject(job, -1)
    job.Detach()
    from moexutils import delivery_events
    delivery_events.start()
    delay = 5
    while True:
        started = time.monotonic()
        try:
            run_connected()
        except (OSError, RuntimeError) as exc:
            if time.monotonic() - started >= 180:
                delay = 5
            with (BASE/'worker.log').open('a', encoding='utf-8') as log:
                print(time.strftime('%Y-%m-%d %H:%M:%S'), type(exc).__name__, exc,
                      f'reconnecting in {delay}s', file=log)
            time.sleep(delay)
            delay = min(60, delay * 2)


def run_connected():
    with (BASE/'worker.log').open('ab') as log:
        tunnel = subprocess.Popen([
            str(Path(os.environ['SystemRoot'])/'System32/OpenSSH/ssh.exe'),
            '-N', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
            '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=20',
            '-o', 'ServerAliveCountMax=3', '-o', 'ConnectTimeout=10',
            '-L', '127.0.0.1:14201:127.0.0.1:4200', 'soyo'],
            stdout=log, stderr=log)
        try:
            print_line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} SSH pid={tunnel.pid}\n'
            log.write(print_line.encode())
            log.flush()
            local = build_opener(ProxyHandler({}))
            for _ in range(30):
                time.sleep(0.5)
                if tunnel.poll() is not None:
                    raise RuntimeError('SSH tunnel failed')
                try:
                    with local.open(API+'/health', timeout=2) as reply:
                        if reply.read() == b'true':
                            break
                except OSError:
                    continue
            else:
                raise RuntimeError('SOYO API unavailable')
            worker = subprocess.Popen([sys.executable, '-m', 'prefect', 'worker', 'start',
                                       '--pool', POOL, '--type', 'process', '--name', 'moex-windows-01',
                                       '--limit', '1'], cwd=ROOT, stdout=log, stderr=log)
            try:
                while tunnel.poll() is None and worker.poll() is None:
                    time.sleep(3)
                raise RuntimeError('Tunnel or worker exited')
            finally:
                if worker.poll() is None:
                    worker.terminate()
                worker.wait()
        finally:
            if tunnel.poll() is None:
                tunnel.terminate()
            tunnel.wait()


def submit():
    from prefect.client.orchestration import get_client
    from prefect.exceptions import ObjectNotFound
    from moexutils.soyo_export import export
    with get_client(sync_client=True) as client:
        workers = client.read_workers_for_work_pool(POOL)
        if not any(w.name == 'moex-windows-01' and w.status == 'ONLINE' for w in workers):
            raise RuntimeError('Windows worker is offline')
        try:
            deployment = client.read_deployment_by_name(NAME)
        except ObjectNotFound:
            identity = client.create_deployment(
                flow_id=client.create_flow(export), name='windows-manual',
                work_pool_name=POOL, path=str(ROOT), entrypoint='moexutils/soyo_export.py:export',
                job_variables={'working_dir': str(ROOT)}, schedules=[], concurrency_limit=1)
            deployment = client.read_deployment(identity)
        if (deployment.work_pool_name != POOL or deployment.schedules
                or deployment.entrypoint != 'moexutils/soyo_export.py:export'
                or deployment.path != str(ROOT)):
            raise RuntimeError('Unexpected deployment configuration')
        run = client.create_flow_run_from_deployment(deployment.id, name='MOEX · экспорт на Windows')
        print(run.id, flush=True)


def project_environment(config):
    """Project paths are local worker configuration, never flow parameters."""
    if not config.is_file():
        return {}
    roots = json.loads(config.read_bytes())
    allowed = {'finance': 'MOEX_FINANCE_ROOT', 'moex-analytics': 'MOEX_ANALYTICS_ROOT',
               'futures-analytics': 'FUTURES_ANALYTICS_ROOT'}
    if not isinstance(roots, dict):
        raise ValueError('Invalid project roots file')
    result = {}
    for project, path in roots.items():
        if project not in allowed or not isinstance(path, str) or not Path(path).is_absolute():
            raise ValueError('Invalid per-project root')
        folder = Path(path)
        if project == 'finance':
            for name in ('moexutils', 'vectorbt', 'dividends'):
                target = (folder / name).resolve(strict=True)
                if not target.is_dir() or any(p.casefold() in ('yandex.disk', 'yandexdisk', 'yandex disk')
                                              for p in target.parts):
                    raise ValueError('Expected independent local finance inputs')
        elif folder.name != project:
            raise ValueError('Invalid per-project root')
        result[allowed[project]] = path
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['worker', 'submit'])
    args = parser.parse_args()
    BASE.mkdir(parents=True, exist_ok=True)
    os.environ.update(PREFECT_API_URL=API, PREFECT_HOME=str(BASE/'prefect'),
                      PREFECT_SERVER_EPHEMERAL_ENABLED='false', PYTHONUTF8='1',
                      PREFECT_SERVER_ANALYTICS_ENABLED='false', NO_PROXY='localhost,127.0.0.1')
    os.environ.update(project_environment(BASE / 'project-roots.json'))
    if args.action == 'worker':
        supervise()
    else:
        submit()


if __name__ == '__main__':
    main()
