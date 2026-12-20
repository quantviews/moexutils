"""Read-only inventory for #8. Prints counts, never rates or market data."""
import argparse
import json
import re
from datetime import datetime, timezone

from moexutils import lake

PATTERN = (r"spfi|(^|[^a-z])sdfi([^a-z]|$)|спфи|keyrte|keyqte|ruoqte|keyrate|ruonia|руониа|"
           r"rub[-_ ]?(irs|ois|old[-_ ]?(irskey|oisruo))|своп.кр|swap.?curve")
START = "2020-01-01"
END = "2027-01-01"


def rows(con, sql, params=None):
    query = con.execute(sql, params or [])
    names = [col[0] for col in query.description]
    return [dict(zip(names, row, strict=True)) for row in query.fetchall()]


def inspect(con, snapshot_id):
    snapshot = rows(con, "select snapshot_id, snapshot_time from ducklake_snapshots('lake') "
                         "where snapshot_id = ?", [snapshot_id])
    if not snapshot:
        raise ValueError(f"Snapshot {snapshot_id} unavailable. No fallback to latest.")
    tables, views = lake.tables(con), lake.views(con)
    metadata = rows(con, "select table_name, column_name from information_schema.columns "
                         "where table_catalog = 'lake' and regexp_matches(lower(column_name), ?) "
                         "order by 1, 2", [PATTERN + "|tenor|swaprate|curve"])
    catalog = dict(
        tables=len(tables), views=len(views),
        candidate_names=[t for t in tables + views if re.search(PATTERN + "|swap|curve|key_rate", t, re.I)],
        candidate_columns=metadata,
        first_retained=rows(con, "select min(snapshot_time) as first_time from ducklake_snapshots('lake')")[0],
    )

    def table(name):
        return lake.ref(name, snapshot_id)

    identifiers = {}
    for name, expr in [("indexes_all", "concat_ws(' ', SECID, NAME, SHORTNAME)"),
                       ("indexes", "ticker"), ("currency", "concat_ws(' ', SECID, SHORTNAME)"),
                       ("currency_fixings", "SECID")]:
        code = "ticker" if name == "indexes" else "SECID"
        identifiers[name] = rows(con, f"""
            select {code} as instrument, count(*) as observations, min(date) as first_day, max(date) as last_day
            from {table(name)} where date >= ? and date < ?
            and regexp_matches(lower({expr}), ?) group by 1 order by 1
        """, [START, END, PATTERN])

    con.execute(f"select * from {table('meta_calendar_entries')} limit 0")
    columns = [c[0] for c in con.description]
    rules = rows(con, f"""select count(*) as matches from {table('meta_calendar_rules')}
                       where regexp_matches(lower(concat_ws(' ', finding, limitation)), ?)""", [PATTERN])
    sql = f"""
        with years as (select unnest(range(2020, 2027)) as yr),
        r as (
            select year(date) as yr, count(*) as ruonia_rows, count(distinct date) as ruonia_dates,
                   count(*) - count(rate) as missing_ruonia, count(*) - count(published) as missing_publication,
                   count(*) filter (published < date) as published_before_date,
                   count(*) filter (published = date) as published_same_day,
                   count(*) filter (published > date) as published_later_day,
                   min(date) as first_fixing, max(date) as last_fixing
            from {table('ruonia')} where date >= ? and date < ? group by 1
        ), k as (
            select year(date) as yr, count(*) as key_rows, count(distinct date) as key_dates,
                   count(*) - count(rate) as missing_key
            from {table('ref_key_rate')} where date >= ? and date < ? group by 1
        )
        select * from years left join r using (yr) left join k using (yr) order by yr
    """
    totals = rows(con, sql, [START, END, START, END])
    if totals != rows(con, sql, [START, END, START, END]):
        raise ValueError("Repeated snapshot aggregates differ")
    return dict(snapshot=snapshot[0], inventory_at_check=catalog, identifier_matches=identifiers,
                calendar_columns=columns, calendar_rule_matches=rules[0]["matches"],
                rate_counts=totals, repeated_rate_counts_equal=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=int, required=True)
    args = parser.parse_args()
    with lake.session(read_only=True, initialize_if_missing=False) as con:
        result = inspect(con, args.snapshot)
    result["checked_at"] = datetime.now(timezone.utc)
    print(json.dumps(result, default=lambda value: value.isoformat(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
