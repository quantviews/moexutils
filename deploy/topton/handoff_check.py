"""Fail closed on divergence from the frozen source. Does not grant write access."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def audit(source, candidate, data):
    if source.resolve() == candidate.resolve():
        raise ValueError('Two independent catalog reports required')
    expected, actual = [json.loads(p.read_bytes()) for p in (source, candidate)]
    ids = expected['snapshots']
    if (not ids or ids != sorted(set(ids)) or ids[-1] != expected['version']
            or not expected['tables'] or not expected['pins'] or not set(expected['pins']) <= set(ids)):
        raise ValueError('Invalid source catalog')
    differences = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    archive = data/'versions/vectorbt/objects'
    objects = list(archive.glob('*/*'))
    if not objects or not (data/'lake').is_dir():
        raise ValueError('Missing data or archive')
    for item in objects:
        if not (item.is_file() and item.resolve().is_relative_to(archive.resolve())
                and re.fullmatch('[a-f0-9]{64}', item.name) and item.name[:2] == item.parent.name):
            raise ValueError('Invalid object path')
        with item.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != item.name:
                raise ValueError('Corrupt VectorBT input')
    return dict(source=expected['version'], candidate=actual['version'],
                source_snapshots=len(ids), candidate_snapshots=len(actual['snapshots']),
                missing=len(set(ids) - set(actual['snapshots'])),
                additional=len(set(actual['snapshots']) - set(ids)),
                pins=len(actual['pins']), tables=len(actual['tables']),
                archive_objects=len(objects), differences=differences)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'candidate', 'data'):
        parser.add_argument(name, type=Path)
    result = audit(**vars(parser.parse_args()))
    print(json.dumps(result))
    if result['differences']:
        raise SystemExit(1)
