from datetime import date
import hashlib
import json

import polars as pl
import pytest

from deploy.topton import mxi_landing as landing

DAY = date(2026, 12, 14)
PREVIOUS = date(2026, 12, 11)


def test_allowlist_and_deduplication():
    files = {f: f.encode() for f in landing.FILES}
    mapped = landing.paths(DAY, files)
    assert mapped[landing.DEL/str(DAY)/'positions.parquet'] == files['positions.parquet']
    digest = hashlib.sha256(files['positions.parquet']).hexdigest()
    assert mapped[landing.JOURNAL/'inputs'/(digest+'.parquet')] == files['positions.parquet']
    with pytest.raises(ValueError):
        landing.paths(DAY, dict(files, unexpected=b''))


def test_immutable_receipt(tmp_path, monkeypatch):
    if landing.os.name == 'nt':
        from types import SimpleNamespace
        monkeypatch.setitem(landing.sys.modules, 'fcntl', SimpleNamespace(LOCK_EX=2, flock=lambda *_: None))
    monkeypatch.setattr(landing, 'private_root', lambda root: root.mkdir(exist_ok=True))
    root = tmp_path/'shadow'
    files = {f: f.encode() for f in landing.FILES}
    monkeypatch.setattr(landing, 'verify', lambda *_: dict(recorded_at='2020-12-14T07:00:01Z'))
    first = landing.receive(root, DAY, files)
    assert first == landing.receive(root, DAY, files)
    with pytest.raises(ValueError, match='Conflicting'):
        landing.receive(root, DAY, dict(files, **{'status.json': b'other'}))
    (root/str(DAY)/landing.DEL/str(DAY)/'calendar.parquet').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Corrupt'):
        landing.accepted(root, DAY)


def test_monday_late_arrival_and_mismatched_positions(tmp_path, monkeypatch):
    import duckdb
    folder = tmp_path/str(DAY)/landing.DEL/str(DAY)
    folder.mkdir(parents=True)
    pl.DataFrame({'date': [PREVIOUS, DAY]}).write_parquet(folder/'calendar.parquet')
    receipt = dict(received_at='2026-12-14T17:00:00Z',
                   audit=dict(last_positions=str(PREVIOUS), cutoff='2026-12-14T10:00:00+03:00',
                              available_at='2026-12-14T09:30:00+03:00', decision='d', pointer='p'))
    monkeypatch.setattr(landing, 'accepted', lambda *_: json.loads(json.dumps(receipt)))

    class Reader:
        def execute(self, query, params=None):
            return con.execute(query.replace("ducklake_snapshots('lake')", 'snapshots')
                               .replace(' AT (VERSION => 7)', ''), params)

    with duckdb.connect() as con:
        con.execute('CREATE SCHEMA lake')
        con.execute("CREATE TABLE snapshots AS SELECT 7 snapshot_id, TIMESTAMPTZ '2026-12-13 10:00:00Z' snapshot_time")
        con.execute("CREATE TABLE lake.update_runs AS SELECT TIMESTAMP '2026-12-13 12:00' run_id, "
                    "TIMESTAMP '2026-12-13 12:05' finished, 'issues' status, 1 issues, 'update' AS mode")
        con.execute('CREATE TABLE lake.quality_log AS SELECT run_id FROM lake.update_runs')
        con.execute("CREATE TABLE lake.futures_open_positions AS SELECT DATE '2026-12-11' AS date, "
                    "'MXI' asset, i is_fiz, 10 open_position_long, 5 open_position_short FROM range(2) r(i)")
        con.execute('SELECT * FROM lake.futures_open_positions').pl().write_parquet(folder/'positions.parquet')
        result = landing.market_check(Reader(), tmp_path, DAY)
        assert not result['received_by_cutoff'] and not result['autonomous']
        con.execute('UPDATE lake.futures_open_positions SET open_position_long=20')
        with pytest.raises(ValueError, match='positions mismatch'):
            landing.market_check(Reader(), tmp_path, DAY)
