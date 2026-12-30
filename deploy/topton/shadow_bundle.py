"""Build a private offline shadow bundle. Never include .git, credentials or trading commands."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

PROJECTS = {
    'moexutils': ['moexutils/**/*.py', 'metadata/*', 'update_data.py'],
    'vectorbt': ['src/**/*.py', 'config/*.yaml', 'config/*.json', 'scripts/revalidate.py'],
    'futures-analytics': ['futures_analytics/**/*.py', 'configs/*.json', 'scripts/build_mxi_today.py',
                          'outputs/mxi-targets-v1/*.json', 'outputs/mxi-forward-v1/decisions/*.json',
                          'outputs/mxi-forward-v1/events/*.json', 'outputs/mxi-paper-v2/start.json',
                          'outputs/mxi-paper-v2/intents/*.json', 'outputs/mxi-paper-v2/days/*.json',
                          'outputs/mxi-paper-v2/targets/*.json'],
    'moex-analytics': ['moex_analytics/**/*.py', 'scripts/monitor_portfolio_daily.py'],
    'dividends': ['*.py', 'metadata/*.json', 'metadata/fx/*.xml', 'data/raw/*.csv', 'data/*.csv',
                  'issuer_events/**/*.py', 'issuer_messages/**/*.py', 'dividend_events/**/*.py'],
}


def package(finance, inventory, target):
    hashes = {}
    with tarfile.open(target, 'x:gz') as tar:
        def add(name, payload):
            if name in hashes or name.startswith('/') or '..' in Path(name).parts:
                raise ValueError(name)
            hashes[name] = hashlib.sha256(payload).hexdigest()
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(payload), 0o600
            tar.addfile(info, io.BytesIO(payload))

        for project, patterns in PROJECTS.items():
            root = finance / project
            for pattern in [*patterns, 'pyproject.toml', 'README.md']:
                for p in sorted(root.glob(pattern)):
                    if p.is_file() and ' (a copy' not in p.name:
                        if not p.resolve().is_relative_to(root.resolve()):
                            raise ValueError('External project link')
                        add('finance/' + project + '/' + p.relative_to(root).as_posix(), p.read_bytes())
        v = finance / 'vectorbt'
        date = json.loads((v/'config/revalidation_baseline.json').read_bytes())['data_end']
        for filename in ('manifest.json', 'returns.parquet'):
            rel = f'outputs/snapshots/{date}/{filename}'
            add('finance/vectorbt/' + rel, (v/rel).read_bytes())
        audit = max((v/'outputs/history-audits').glob('*/audit.json'))
        add('audit.json', audit.read_bytes())
        journal = finance/'futures-analytics/outputs/mxi-forward-v1'
        events = [json.loads(p.read_bytes()) for p in sorted((journal/'events').glob('*.json'))]
        day = [e for e in events if e['status'] == 'signal_recorded'][-1]
        from pathlib import PureWindowsPath
        decision = json.loads((journal/'decisions'/PureWindowsPath(day['decision']).name).read_bytes())
        for key in ('positions', 'calendar', 'tradable'):
            name = decision['source_files'][key]['sha256'] + '.parquet'
            if len(name) != 72 or set(name[:-8]) - set('0123456789abcdef'):
                raise ValueError('Unsafe MXI digest')
            add('finance/futures-analytics/outputs/mxi-forward-v1/inputs/' + name,
                (journal/'inputs'/name).read_bytes())
        projects = json.loads((inventory/'projects.yaml').read_text('utf-8-sig'))
        names = {*PROJECTS, 'moex-data', 'research-program-2027'}
        selected = [dict(id=p['id'], name=p['name']) for p in projects if p['name'] in names]
        datasets = json.loads((inventory/'datasets.yaml').read_text('utf-8-sig'))
        ids = {p['id'] for p in selected}
        mapped = [dict(id=d['id'], project_id=d['project_id']) for d in datasets if d['project_id'] in ids]
        add('inventory/projects.yaml', json.dumps(selected).encode())
        add('inventory/datasets.yaml', json.dumps(mapped).encode())
        add('sources.json', json.dumps(hashes, sort_keys=True).encode())
    print(len(hashes), hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('finance', 'inventory', 'target'):
        parser.add_argument(key, type=Path)
    package(**vars(parser.parse_args()))
