import duckdb
import pytest
from moexutils.edition_values import fingerprint, compare


def test_revisions():
    with duckdb.connect() as db:
        db.execute("""CREATE TABLE s AS SELECT DATE '2026-01-01' AS date, 'a' AS assetcode,
                      1 AS updatetime, 1 AS observed_at, 2 AS price""")
        def snap():
            return dict(version="v", tables={"x":fingerprint(db,"futures_risk_limits","s","date")})
        a = snap()
        db.execute("UPDATE s SET observed_at=3")
        assert not any(compare(a,snap())["x"][k] for k in ("values","editions","keys"))
        db.execute("INSERT INTO s SELECT date,assetcode,updatetime,2,7 FROM s")
        assert compare(a,snap())["x"]["editions"]
        db.execute("UPDATE s SET price=8 WHERE observed_at=3")
        assert compare(a,snap())["x"]["values"]
        db.execute("UPDATE s SET assetcode='b'")
        assert compare(a,snap())["x"]["keys"]
        with pytest.raises(ValueError):
            compare(a,dict(snap(),version="v2"))
