"""Read-only fingerprints by trading date for an isolated replay or the Windows writer."""
from datetime import date
import json
from pathlib import Path
import sys

import duckdb

sys.path.insert(0, str(Path.cwd()))
from moexutils import lake
from moexutils.control_center import TABLES


def measure(con, table, version, day):
    if table not in TABLES:
        raise ValueError('Unknown market table')
    source = f'lake."{table}" AT (VERSION => {int(version)})'
    keys = ','.join(f'"{k}"' for k in lake.TABLE_KEYS[table])
    cols = con.execute(f'DESCRIBE SELECT * FROM {source}').fetchall()
    hashes = ','.join(f'sum(hash(row({keys}),"{c[0]}")::HUGEINT)' for c in cols)
    missing = ' OR '.join(f'"{k}" IS NULL' for k in lake.TABLE_KEYS[table])
    stats = con.execute(f"""
        SELECT count(*), count(distinct row({keys})), count(*) FILTER (WHERE {missing}),
               sum(hash(row({keys}))::HUGEINT), sum(hash(t)::HUGEINT), bit_xor(hash(t)), {hashes}
        FROM (SELECT * FROM {source} WHERE date=?) t""", [day]).fetchone()
    return dict(rows=stats[0], unique=stats[1], null_keys=stats[2], keys=stats[3],
                values=stats[4:6], schema=[c[:2] for c in cols],
                columns=dict(zip((c[0] for c in cols), stats[6:], strict=True)))


def diff(a, b):
    if not a['rows'] or not b['rows']:
        return ['missing']
    if any(v['unique'] != v['rows'] or v['null_keys'] for v in (a, b)):
        return ['invalid_keys']
    if a['schema'] != b['schema']:
        return ['schema']
    if (a['rows'], a['keys']) != (b['rows'], b['keys']):
        return ['keys']
    return [k for k in a['columns'] if a['columns'][k] != b['columns'][k]] or (
        [] if a['values'] == b['values'] else ['values'])


def compare_reports(left, right):
    if left['duckdb'] != right['duckdb'] or not left['days'] or left['days'].keys() != right['days'].keys():
        raise ValueError('Different DuckDB versions or dates')
    result = {}
    for day, tables in left['days'].items():
        other = right['days'][day]
        if set(tables) != set(TABLES) or set(other) != set(TABLES):
            raise ValueError('Incomplete table inventory')
        result[day] = {t: errors for t in TABLES if (errors := diff(tables[t], other[t]))}
    return result


def collect(days):
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        con.execute("SET TimeZone='Europe/Moscow'")
        sid = con.execute("SELECT max(snapshot_id) FROM ducklake_snapshots('lake')").fetchone()[0]
        runs = con.execute(f"""SELECT run_id,finished,status,issues,warnings FROM lake.update_runs
            AT (VERSION => {int(sid)}) WHERE mode='update' ORDER BY 1 DESC LIMIT 3""").fetchall()
        checks = con.execute(f"""SELECT run_id,"check", count(*) FROM lake.quality_log
            AT (VERSION => {int(sid)}) WHERE run_id >= ? GROUP BY ALL ORDER BY 1,2""",
                             [runs[-1][0]]).fetchall()
        return dict(version=sid, duckdb=duckdb.__version__, runs=runs, checks=checks,
                    days={str(day): {t: measure(con, t, sid, day) for t in TABLES} for day in days})


if __name__ == '__main__':
    if sys.argv[1:2] == ['--compare'] and len(sys.argv) == 4:
        result = compare_reports(*(json.loads(Path(p).read_bytes()) for p in sys.argv[2:]))
        print(json.dumps(result, indent=2))
        raise SystemExit(2 if any(result.values()) else 0)
    if len(sys.argv) < 2:
        raise SystemExit('Specify ISO trading dates')
    print(json.dumps(collect([date.fromisoformat(d) for d in sys.argv[1:]]), default=str))
