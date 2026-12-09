"""Prepare private review manifests; never initialize, stage, upload or alter a repository."""
import argparse
import hashlib
import json
from pathlib import Path
import re

DENIED_DIRS = {'.git', '.venv', 'venv', '__pycache__', 'data', 'outputs', 'cache',
               'logs', 'reports', 'artifacts', 'node_modules', '.pytest_cache', '.mypy_cache'}
CODE_DIRS = {'src', 'scripts', 'tests', 'configs', 'config', '.github'}
CODE_EXTENSIONS = {'.py', '.toml', '.yaml', '.yml', '.json', '.ps1', '.cmd', '.bat', '.sh'}
ROOT_FILES = {'pyproject.toml', 'requirements.txt', 'requirements-dev.txt', '.gitignore',
              'LICENSE', 'Makefile'}
SECRET = re.compile(r'(?im)(?:api[_-]?key|password|token|secret)\s*[:=]\s*[\"\'][^\"\'\n]{8,}[\"\']|-----BEGIN .*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{20,}')


def manifest(root):
    root = Path(root)
    rows = []
    # Do not follow directory junctions/symlinks into external data roots.
    import os
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if d not in DENIED_DIRS and not (Path(folder)/d).is_symlink()
                   and not getattr(Path(folder)/d, 'is_junction', lambda: False)()]
        for name in sorted(files):
            path = Path(folder)/name
            rel = path.relative_to(root)
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                continue
            allowed = (len(rel.parts) == 1 and (name in ROOT_FILES or path.suffix == '.py')) or (
                rel.parts[0] in CODE_DIRS and path.suffix.lower() in CODE_EXTENSIONS)
            if not allowed or name.startswith('.env') or path.stat().st_size > 1_000_000:
                continue
            raw = path.read_bytes()
            text = raw.decode('utf-8-sig', errors='replace')
            rows.append({'path': rel.as_posix(), 'bytes': len(raw),
                         'sha256': hashlib.sha256(raw).hexdigest(),
                         'review': 'possible_secret' if SECRET.search(text) else 'manual_review_required'})
    return {'project': root.name, 'proposed_visibility': 'private', 'remote_created': False,
            'ready_to_push': False, 'files': sorted(rows, key=lambda x: x['path']),
            'limitations': ['Allowlist candidates only; not a secret or licensing clearance',
                            'Documentation, notebooks, market data and generated outputs excluded by default',
                            'Review config values and history separately before staging; no git add --all']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for root in args.roots:
        doc = manifest(root)
        raw = (json.dumps(doc, ensure_ascii=False, indent=2)+'\n').encode()
        path = args.output/f'{root.name}-{hashlib.sha256(raw).hexdigest()}.json'
        if not path.exists():
            with path.open('xb') as f:
                f.write(raw)
        print(f'{root.name}: {len(doc["files"])} candidates; manual review required; {path.name}')


if __name__ == '__main__':
    main()
