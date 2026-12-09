"""Manual Prefect entrypoints. Import registers no deployment or schedule."""
from pathlib import Path
import subprocess
import sys

from prefect import flow


def command(job, finance_root, portfolio_root):
    root = Path(finance_root)
    commands = {
        'moex-quality': ('moexutils', [sys.executable, 'update_data.py', '--check']),
        'moex-nightly': ('moexutils', [sys.executable, 'update_data.py']),
        'vectorbt-revalidation': ('vectorbt', [sys.executable, 'scripts/revalidate.py']),
        'futures-mxi-report': ('futures-analytics', [sys.executable, 'scripts/build_mxi_today.py']),
        # Deliberately omit --send: calculations only, no notifications or orders.
        'moex-portfolio-watch': ('moex-analytics', [sys.executable, 'scripts/monitor_portfolio_daily.py', str(portfolio_root)]),
    }
    if job not in commands:
        raise ValueError('Unknown financial job')
    project, argv = commands[job]
    return root/project, argv


@flow(name='quantviews-financial-existing-calculation', retries=0, log_prints=False)
def existing_calculation(job: str, finance_root: str, portfolio_root: str, log_path: str,
                         execution_approved: bool = False):
    """Explicit execution gate prevents accidental overlap before scheduler cutover."""
    if not execution_approved:
        raise ValueError('Execution disabled until manual approval or agreed scheduler cutover')
    cwd, argv = command(job, finance_root, portfolio_root)
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Private output stays on the worker; do not ingest portfolio logs into Prefect.
    with target.open('xb') as output:
        result = subprocess.run(argv, cwd=cwd, stdout=output, stderr=subprocess.STDOUT,
                                timeout=7200, check=False)
    if result.returncode:
        raise RuntimeError(f'{job} exited with code {result.returncode}; inspect worker log')
    return {'job': job, 'exit_code': 0, 'domain_acceptance': 'inspect producer export; exit code alone is insufficient'}


@flow(name='quantviews-financial-operational-export', retries=0, log_prints=False)
def operational_export(output: str, inventory_root: str, finance_root: str,
                       research_root: str, data_root: str, portfolio_root: str):
    """Run the read-only collector in a process with its own data-root configuration."""
    result = subprocess.run([sys.executable, '-m', 'moexutils.control_center', '--output', output,
        '--inventory-root', inventory_root, '--finance-root', finance_root,
        '--research-root', research_root, '--data-root', data_root, '--portfolio-root', portfolio_root],
        capture_output=True, text=True, timeout=600)
    if result.returncode:
        raise RuntimeError('Operational export failed; no new accepted release')
    return {'status': 'exported', 'output': output}
