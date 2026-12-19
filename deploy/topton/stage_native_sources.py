"""Copy allowlisted source files to a fresh private staging directory on TOPTON."""
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile


def build(finance, research):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w:gz') as archive:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o600
            archive.addfile(info, io.BytesIO(data))

        scripts = finance/'moex-analytics/scripts'
        for script in ('collect_telegram_channels.py', 'check_portfolio_trading_day.py',
                       'collect_private_portfolio.py'):
            add('analytics/scripts/'+script, (scripts/script).read_bytes())
        for module in ('__init__.py', 'config.py', 'live/__init__.py', 'live/tls.py'):
            add('rl/src/rlmoex/'+module, (finance/'RL/src/rlmoex'/module).read_bytes())
        packages = finance/'RL/.venv/Lib/site-packages'
        for item in (packages/'tinkoff').rglob('*.py'):
            add('sdk/'+item.relative_to(packages).as_posix(), item.read_bytes())
        dist = packages/'tinkoff_investments-0.2.0b117.dist-info'
        for item in [dist/'METADATA', *dist.glob('licenses/*')]:
            add('sdk/'+item.relative_to(packages).as_posix(), item.read_bytes())

        add('research/scripts/control_center.py', (research/'scripts/control_center.py').read_bytes())
        fields = ('id title type status status_reviewed target target_submission target_publication '
                  'target_manuscript actual_submission actual_publication next_action').split()
        filtered = io.StringIO()
        writer = csv.DictWriter(filtered, fieldnames=fields)
        writer.writeheader()
        with (research/'registry/publications.csv').open(encoding='utf-8-sig', newline='') as src:
            for row in csv.DictReader(src):
                writer.writerow({key: row[key] for key in fields})
        add('research/registry/publications.csv', filtered.getvalue().encode())
        for path in (research/'papers/data').glob('*.json'):
            doc = json.loads(path.read_bytes())
            subset = {key: doc[key] for key in ('milestone', 'blockers')}
            add('research/papers/data/'+path.name, json.dumps(subset).encode())
    return stream.getvalue()


if __name__ == '__main__':
    payload = build(Path(__file__).resolve().parents[3], Path(sys.argv[1]))
    subprocess.run(['ssh', '-o', 'BatchMode=yes', 'topton',
                    'set -eu; umask 077; cd /data/moex/transition; '
                    'd=$(mktemp -d sources.XXXXXXXX); tar -xzf - -C "$d"; echo "$d"'],
                   input=payload, check=True)
