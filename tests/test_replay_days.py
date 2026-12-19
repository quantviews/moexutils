import json
from datetime import date

import duckdb
import pytest

from deploy.topton.replay_days import TABLES, compare_reports, diff, measure


def test_daily_fingerprint():
    with duckdb.connect() as con:
        con.execute("CREATE SCHEMA lake")
        con.execute("CREATE TABLE lake.bonds AS SELECT DATE '2026-12-14' AS date, "
                    "'A' AS SECID, 'TQOB' AS BOARDID, 99 AS price")

        class Fixture:
            def execute(self, query, *args):
                assert ' AT (VERSION => 7)' in query
                return con.execute(query.replace(' AT (VERSION => 7)', ''), *args)

        def read():
            return measure(Fixture(), 'bonds', 7, date(2026, 12, 14))

        a = read()
        con.execute("INSERT INTO lake.bonds VALUES ('2026-12-15','A','TQOB',90)")
        assert diff(a, read()) == []
        con.execute("UPDATE lake.bonds SET price=100")
        assert diff(a, read()) == ['price']
        con.execute("UPDATE lake.bonds SET SECID='B'")
        assert diff(a, read()) == ['keys']
        con.execute("INSERT INTO lake.bonds SELECT * FROM lake.bonds")
        assert diff(a, read()) == ['invalid_keys']
        con.execute('DELETE FROM lake.bonds')
        assert diff(read(), read()) == ['missing']


def test_refuse_different_or_incomplete_reports():
    report = dict(duckdb='1', days={'day': {t: {'rows': 0} for t in TABLES}})
    assert len(compare_reports(report, json.loads(json.dumps(report)))['day']) == len(TABLES)
    with pytest.raises(ValueError):
        compare_reports(report, dict(report, duckdb='2'))
    with pytest.raises(ValueError):
        compare_reports(report, dict(report, days={'day': {}}))
