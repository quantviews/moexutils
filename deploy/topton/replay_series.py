"""Replay a captured ISS series response on an exported registry without writing to DuckLake."""
import hashlib
from pathlib import Path
import sys
import polars as pl
import requests

sys.path.insert(0, str(Path.cwd()))
from moexutils import lake, options


class Capture:
    def __init__(self, path):
        self.payload = path.read_bytes()

    def get(self, url, params):
        if url != options.URL + '.json' or params != {'show_expired': 1}:
            raise ValueError('Unexpected ISS request')
        response = requests.Response()
        response.status_code = 200
        response._content = self.payload
        return response


def replay(old, capture):
    rows = options.fetch_series(session=capture).join(
        old.select('name', *options.LOT_FIELDS), on='name', how='left')
    changed = lake.changed_rows(old, rows, lake.TABLE_KEYS['options_series'])
    kept = old.join(changed.select('name'), on='name', how='anti')
    result = pl.concat([kept, changed.select(old.columns).cast(old.schema)]).sort('name')
    if result['name'].n_unique() != result.height:
        raise ValueError('Non-unique series')
    return result, changed.height


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    original = pl.read_parquet(root/'series.parquet')
    for sample in sorted((root/'samples').glob('*.json')):
        capture = Capture(sample)
        result, changes = replay(original, capture)
        print(hashlib.sha256(capture.payload).hexdigest(),
              hashlib.sha256(result.write_csv().encode()).hexdigest(),
              changes, result.height)
