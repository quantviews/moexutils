import hashlib
from io import BytesIO
import json
from types import SimpleNamespace

import duckdb
import pytest

from moexutils import topton
from moexutils import lake


def header():
    return dict(schema=2, tables={'bonds': [1, 2, 2]}, database='moex_run36163', version=30, duckdb=duckdb.__version__,
                catalog_size=8, catalog_sha256='0'*64,
                files=[['main/bonds/2026/test.parquet', 3, 'a'*64]])


@pytest.mark.parametrize('bad', ['main/../evil.parquet', 'main//x.parquet', 'C:/x.parquet',
                                 'main/x:alt.parquet', 'main/table.csv', r'main/a\..\x.parquet'])
def test_invalid_path(bad):
    doc = header()
    doc['files'][0][0] = bad
    with pytest.raises(ValueError):
        topton.validate(doc)


def test_partial_download_keeps_previous(tmp_path):
    catalog = b'old'
    digest = hashlib.sha256(catalog).hexdigest()
    (tmp_path/f'29-{digest}.ducklake').write_bytes(catalog)
    pointer = json.dumps(dict(version=29, sha256=digest)).encode()
    (tmp_path/'current.json').write_bytes(pointer)
    proc = SimpleNamespace(stdout=BytesIO(json.dumps(header()).encode()+b'\npartial'), stdin=BytesIO())
    with pytest.raises(EOFError):
        topton.publish(tmp_path, proc)
    assert (tmp_path/'current.json').read_bytes() == pointer
    assert topton.current(tmp_path)[0].read_bytes() == catalog


def test_existing_directory_refused(tmp_path):
    (tmp_path/'protected').touch()
    with pytest.raises(ValueError):
        topton.sync(tmp_path)


def test_immutable_paths_and_bad_hash(tmp_path):
    (tmp_path/'parquet.json').write_text(json.dumps({header()['files'][0][0]: 'b'*64}))
    proc = SimpleNamespace(stdout=BytesIO(json.dumps(header()).encode()+b'\n'))
    with pytest.raises(ValueError, match='Immutable'):
        topton.publish(tmp_path, proc)
    with pytest.raises(ValueError, match='Checksum'):
        topton.receive(BytesIO(b'abc'), tmp_path/'sample', 3, '0'*64)


def test_logical_check_and_read_only_default(tmp_path, monkeypatch):
    catalog = tmp_path/'catalog.ducklake'
    with duckdb.connect() as db:
        db.execute(f"ATTACH 'ducklake:{catalog.as_posix()}' AS lake (DATA_PATH '{tmp_path.as_posix()}/lake/')")
        db.execute("CREATE TABLE lake.bonds AS SELECT 'OFZ' AS name, DATE '2026-12-11' AS date")
        version = db.execute("select max(snapshot_id) from ducklake_snapshots('lake')").fetchone()[0]
        row = db.execute("select count(*),sum(hash(x)::hugeint),bit_xor(hash(x)) from lake.bonds x").fetchone()
    assert topton.check(catalog, version, {'bonds': list(row)}) > 0
    with pytest.raises(ValueError, match='differs'):
        topton.check(catalog, version, {'bonds': [1, 0, 0]})
    monkeypatch.setattr(lake, '_READER', True)
    monkeypatch.setattr(lake, '_READER_ROOT', tmp_path, raising=False)
    monkeypatch.setattr(lake, '_READER_CATALOG', catalog, raising=False)
    with lake.session() as con:
        assert con.execute("SELECT name FROM lake.bonds").fetchone() == ('OFZ',)
        with pytest.raises(duckdb.Error, match='read-only'):
            con.execute('CREATE TABLE lake.reader_probe AS SELECT 1')
