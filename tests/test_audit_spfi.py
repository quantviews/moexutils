"""Exercise the audit and schema in isolation, without a live catalog."""
from datetime import datetime
from pathlib import Path

import duckdb
import pytest

from scripts import audit_spfi, check_spfi_directory


def test_snapshot_inventory(monkeypatch):
    with duckdb.connect() as con:
        con.execute("""
            create macro ducklake_snapshots(catalog_name) as table
              select 7 as snapshot_id, timestamp '2026-12-19' as snapshot_time;
            create table indexes_all as select date '2024-01-01' as date,
              'RUB-IRS-KEYRTE' as SECID, '' as NAME, '' as SHORTNAME;
            create table indexes as select date, 'RUB-OIS-RUOQTE' as ticker from indexes_all;
            create table currency as select date, 'USDFIX' as SECID, '' as SHORTNAME from indexes_all;
            create table currency_fixings as from currency;
            create table meta_calendar_entries(tradedate date);
            create table meta_calendar_rules(finding varchar, limitation varchar);
            create table ref_key_rate as select date, 1.0 as rate from indexes_all;
            create table ruonia(date date, rate double, published date);
            insert into ruonia values ('2024-01-09', 1, '2024-01-10'), ('2024-01-10', 2, null),
                                      ('2024-01-10', null, '2024-01-09');
        """)
        calls = []

        def ref(name, version):
            calls.append(version)
            return name

        monkeypatch.setattr(audit_spfi.lake, 'ref', ref)
        monkeypatch.setattr(audit_spfi.lake, 'tables', lambda con: ['ruonia', 'ref_key_rate'])
        monkeypatch.setattr(audit_spfi.lake, 'views', lambda con: [])
        with pytest.raises(ValueError, match='No fallback'):
            audit_spfi.inspect(con, 8)
        assert not calls
        result = audit_spfi.inspect(con, 7)
        assert set(calls) == {7}
        matches = result["identifier_matches"]
        assert matches["indexes_all"][0]["instrument"] == "RUB-IRS-KEYRTE"
        assert matches["indexes"][0]["instrument"] == "RUB-OIS-RUOQTE"
        assert matches["currency_fixings"] == []
        assert matches["currency"] == []
        year = result["rate_counts"][4]
        assert year["yr"] == 2024
        assert (year["ruonia_rows"], year["ruonia_dates"]) == (3, 2)
        assert year["published_before_date"] == year["published_later_day"] == 1
        assert year["missing_ruonia"] == year["missing_publication"] == 1
        assert year["key_dates"] == 1
        assert result["repeated_rate_counts_equal"]


def test_directory_preserves_archives_and_distinct_units():
    old = ['RUB-OLD-IRSKEY', '2022-05-12', '2023-11-15', 'Percentage', 'IRS', 'external']
    new = ['RUB-IRS-KEYRTE', '2023-07-03', '2026-12-18', 'Fraction', 'IRS', 'MOEX']
    block = dict(columns=['curveid', 'date_from', 'date_till', 'unit', 'title', 'methodology'],
                 data=[old, new])
    assert {r['curveid']: r['unit'] for r in check_spfi_directory.select_curves(block)} == {
        old[0]: 'Percentage', new[0]: 'Fraction'}
    assert 'RUB-OLD-OISRUO' in check_spfi_directory.CODES
    assert 'RUB-IRS-KEYRATE' in check_spfi_directory.CODES
    with pytest.raises(ValueError):
        check_spfi_directory.select_curves(dict(block, data=[old, old]))


def test_previous_session_uses_only_available_revisions(tmp_path):
    sql = Path(__file__).resolve().parents[1] / 'docs' / 'sql'
    with duckdb.connect() as con:
        catalog = (tmp_path / 'spfi.ducklake').as_posix().replace("'", "''")
        con.execute(f"ATTACH 'ducklake:{catalog}' AS spfi_lab")
        con.execute((sql / 'spfi-model.sql').read_text(encoding='utf8'))
        query = (sql / 'spfi-previous.sql').read_text(encoding='utf8')
        con.execute("""
            INSERT INTO spfi_lab.spfi_sessions
            SELECT 'v1', d, d = DATE '2026-12-18', NULL, '2026-12-01 00:00:00+03', 'test'
            FROM unnest([DATE '2026-12-18', DATE '2026-12-19', DATE '2026-12-20']) t(d)
        """)

        def revision(key, published, received, unit='Fraction', value=0.01):
            con.execute('BEGIN')
            con.execute("""
                INSERT INTO spfi_lab.spfi_releases
                (release_id, family, curveid, session_date, edition, observed_at, published_at,
                 first_received_at, source_url, payload_sha256, unit, expected_nodes, qc_status)
                VALUES (?, 'IRS', 'SYNTH', '2026-12-18', 'final', '2026-12-18 18:00:00+03',
                        ?, ?, 'test', sha256(?), ?, 1, 'verified')
            """, [key, published, received, key, unit])
            con.execute("INSERT INTO spfi_lab.spfi_nodes (release_id, tenor, rate_raw) VALUES (?, '3M', ?)",
                        [key, value])
            con.execute('COMMIT')

        def snapshot():
            return con.execute("SELECT max(snapshot_id) FROM ducklake_snapshots('spfi_lab')").fetchone()[0]

        def read(version, deadline='2026-12-21T13:25:00+03:00'):
            assert type(version) is int and version >= 0
            rows = con.execute(query.format(snapshot_id=version), dict(
                curveid='SYNTH', edition='final', calendar_version='v1',
                cutoff=datetime.fromisoformat(deadline))).fetchall()
            return [(row[1], row[-1]) for row in rows]

        revision('first', '2026-12-18 18:10:00+03', '2026-12-18 18:11:00+03')
        initial = snapshot()
        assert read(initial) == [('first', 1)]
        revision('unknown', None, '2026-12-21 12:00:00+03')
        revision('late', '2026-12-21 13:20:00+03', '2026-12-21 13:25:00+03')
        assert read(snapshot()) == [('first', 1)]
        assert read(snapshot(), '2026-12-21T13:25:01+03:00') == [('late', 1)]
        revision('corrected', '2026-12-21 13:30:00+03', '2026-12-21 13:31:00+03', 'Percentage', 2)
        latest = snapshot()
        assert read(latest) == [('first', 1)]
        assert read(latest, '2026-12-21T14:00:00+03:00') == [('corrected', 2)]
        assert read(initial, '2026-12-21T14:00:00+03:00') == [('first', 1)]
        con.execute("UPDATE spfi_lab.spfi_releases SET expected_nodes = 2 WHERE release_id = 'first'")
        assert not read(snapshot())
        con.execute("UPDATE spfi_lab.spfi_releases SET expected_nodes = 1 WHERE release_id = 'first'")
        con.execute("INSERT INTO spfi_lab.spfi_nodes (release_id, tenor) VALUES ('first', '3M')")
        assert not read(snapshot())
        con.execute("DELETE FROM spfi_lab.spfi_sessions WHERE calendar_day = '2026-12-19'")
        assert not read(snapshot(), '2026-12-21T14:00:00+03:00')
        assert read(initial) == [('first', 1)]
