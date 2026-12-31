"""Recheck recent index sessions against current ISS without modifying the lake."""
from collections import Counter

from moexutils import history, iss, lake


def audit_day(day, session):
    keys = ["BOARDID", "SECID"]
    remote = iss.history_day(history.DATASETS["indexes_all"].path, day, session)
    current = lake.query("SELECT BOARDID, SECID FROM lake.indexes_all WHERE date = ?", [day])
    expected = remote.select(keys).rows() if remote.height else []
    actual = current.select(keys).rows()
    if any(not board or not secid for board, secid in expected + actual):
        raise ValueError("Invalid index key")
    if len(set(expected)) != len(expected) or len(set(actual)) != len(actual):
        raise ValueError("Duplicate index key")
    if expected and set(remote["date"].to_list()) != {day}:
        raise ValueError("Wrong ISS date")
    missing = set(expected) - set(actual)
    extra = set(actual) - set(expected)
    return dict(day=str(day), source=len(expected), stored=len(actual),
                missing=dict(Counter(b for b, _ in missing)), extra=dict(Counter(b for b, _ in extra)))


def check_recent():
    days = lake.query("SELECT DISTINCT date FROM lake.indexes_all WHERE date < current_date "
                      "ORDER BY date DESC LIMIT 5")["date"].to_list()
    with iss.make_session() as session:
        reports = [audit_day(day, session) for day in days]
    mismatches = [row for row in reports if row["missing"] or row["extra"]]
    if mismatches:
        raise ValueError(f"indexes_all coverage differs from ISS: {mismatches}")
    return reports
