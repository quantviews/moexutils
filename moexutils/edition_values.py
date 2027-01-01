"""Read-only daily fingerprints for dated MOEX tables, including retained editions."""
from datetime import datetime, timezone
import json

from moexutils import lake


DATES = {"bond_coupons": "coupondate", "bond_offers": "offer_date",
         "bond_amortizations": "amortdate", "futures_parameter_observations": "observed_at",
         "futures_description_observations": "observed_at"}


def quoted(name):
    return '"' + name.replace('"', '""') + '"'


def fingerprint(db, table, source, col):
    schema = sorted((name, kind) for name, kind, *_ in db.execute(f"DESCRIBE SELECT * FROM {source}").fetchall())
    stamped = "observed_at" in lake.TABLE_KEYS[table]
    fields = [k for k, _ in schema if not stamped or k not in ("observed_at", "source_url", "availability")]
    # row_hash includes mutable fields in RMS. Keep it as content, not entity identity.
    keys = [k for k in lake.TABLE_KEYS[table] if k not in ("observed_at", "row_hash")]
    if "row_hash" in lake.TABLE_KEYS[table]:
        keys.extend(k for k in ("assetcode", "level", "t") if k in fields)
    if table == "futures_risk_limits":
        keys.remove("updatetime")
    day = f"CAST({quoted(col)} AS DATE)"
    key = ",".join(map(quoted, keys))
    data = ",".join(map(quoted, fields))
    # Preserve all observed versions separately from the latest per day (or contract).
    part = day + ("," + key if col == "observed_at" else "")
    latest = f"observed_at=max(observed_at) OVER (PARTITION BY {part})" if stamped else "true"
    sql = f"""WITH src AS (
        SELECT {day} d, hash({key}) k, hash({data}) v, {latest} current_row FROM {source}
    ) SELECT d, count(*) FILTER(current_row), sum(k) FILTER(current_row),
        sum(v) FILTER(current_row), bit_xor(v) FILTER(current_row),
        count(*),sum(v),bit_xor(v) FROM src GROUP BY d ORDER BY d"""
    return dict(schema=schema, days={str(d): list(values) for d, *values in db.execute(sql).fetchall()})


def capture(db):
    db.execute("SET TimeZone='Europe/Moscow'")
    snap, stamp = db.execute("SELECT snapshot_id,snapshot_time FROM ducklake_snapshots('lake') "
                             "ORDER BY 1 DESC LIMIT 1").fetchone()
    tables = {}
    for name, in db.execute("SELECT table_name FROM ducklake_table_info('lake') ORDER BY 1").fetchall():
        if name not in lake.TABLE_KEYS or name == "load_state":
            continue
        col = DATES.get(name, "date")
        source = f'lake.{quoted(name)} AT (VERSION => {int(snap)})'
        if col not in [r[0] for r in db.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()]:
            continue
        tables[name] = fingerprint(db, name, source, col)
    return dict(version=db.execute("SELECT version()").fetchone()[0], snapshot=snap,
                committed=stamp.isoformat(), inspected=datetime.now(timezone.utc).isoformat(),
                tables=tables)


def compare(left, right):
    if left["version"] != right["version"]:
        raise ValueError("DuckDB hash versions differ")
    report = {}
    for name in sorted(left["tables"].keys() | right["tables"].keys()):
        a, b = (s["tables"].get(name) for s in (left,right))
        if not a or not b or a["schema"] != b["schema"] or not a["days"] or not b["days"]:
            report[name] = {"unavailable": True}
            continue
        x, y = a["days"], b["days"]
        changed = dict(keys=[], values=[], editions=[])
        for day in sorted(x.keys() | y.keys()):
            if day not in x or day not in y or x[day][:2] != y[day][:2]:
                changed["keys"].append(day)
            elif x[day][2:4] != y[day][2:4]:
                changed["values"].append(day)
            elif x[day][4:] != y[day][4:]:
                changed["editions"].append(day)
        report[name] = dict(days=len(x.keys() | y.keys()), **changed)
    return report


if __name__ == "__main__":
    with lake.connect(read_only=True, initialize_if_missing=False) as con:
        con.execute("SET threads=2")
        print(json.dumps(capture(con)))
