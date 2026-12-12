"""Fingerprint the selected DuckLake snapshot without exporting individual rows."""
import argparse
import json
from pathlib import Path
import sys

import duckdb

sys.path.insert(0, str(Path.cwd()))
from moexutils import lake  # noqa: E402


def fingerprint(con, version, tables, *, ignore_observed=False):
    result = {}
    for name in sorted(tables):
        table = '"' + name.replace('"', '""') + '"'
        columns = '* EXCLUDE (observed_at)' if ignore_observed else '*'
        row = con.execute(f"""
            SELECT count(*), sum(hash(row_value)::HUGEINT), bit_xor(hash(row_value))
            FROM (SELECT {columns} FROM lake.{table} AT (VERSION => {int(version)})) AS row_value
        """).fetchone()
        result[name] = list(row)
    return result


def collect(version=None, *, projection=False):
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        con.execute("SET TimeZone='Europe/Moscow'")
        con.execute("SET threads=4")
        snapshots = [s[0] for s in con.execute(
            "select snapshot_id from ducklake_snapshots('lake') order by 1").fetchall()]
        version = snapshots[-1] if version is None else version
        if version not in snapshots:
            raise ValueError('Unknown snapshot')
        pins = [p[0] for p in con.execute(
            f"select snapshot_id from lake.snapshot_pins AT (VERSION => {int(version)}) order by 1").fetchall()]
        if not projection and not set(pins).issubset(snapshots):
            raise ValueError('Pinned history missing')
        checks = con.execute(f"""
            SELECT "check", object FROM lake.quality_log AT (VERSION => {int(version)})
            WHERE run_id=(SELECT max(run_id) FROM lake.update_runs AT (VERSION => {int(version)}))
            ORDER BY 1, 2
        """).fetchall()
        observations = ['futures_description_observations', 'futures_parameter_observations',
                        'futures_rclimits', 'futures_risk_limits', 'futures_staticparams',
                        'futures_staticparamskeyterm']
        return dict(version=version, duckdb=duckdb.__version__, snapshots=[s for s in snapshots if s <= version],
                    market=fingerprint(con, version, observations, ignore_observed=True),
                    pins=pins, findings=[list(row) for row in checks],
                    tables=fingerprint(con, version, lake.tables(con)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--version', type=int)
    parser.add_argument('--projection', action='store_true', help='Table-only clone without historical snapshots')
    args = parser.parse_args()
    doc = collect(args.version, projection=args.projection)
    args.output.write_text(json.dumps(doc, sort_keys=True), encoding='utf8')
    print(doc['version'], len(doc['snapshots']), len(doc['pins']), len(doc['tables']))
