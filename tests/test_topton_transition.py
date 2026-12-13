import hashlib
import json
from types import SimpleNamespace

import duckdb
import pytest

from moexutils import control_center, options, topton


def test_copied_pointer_is_scoped(tmp_path):
    path = control_center.mxi_path(tmp_path, r'F:\moex-data\observations\file.parquet')
    assert path == tmp_path/'observations/file.parquet'
    assert control_center.mxi_path(tmp_path, str(tmp_path/'file')) == tmp_path/'file'
    for name in ('F:/moex-data/../private', 'F:/another-root/file', 'relative', 'F:/moex-data/a:b'):
        with pytest.raises(ValueError):
            control_center.mxi_path(tmp_path, name)


def test_separate_market_source():
    doc = dict(schema=2, tables={'test': [1]}, database='moex_market', version=1,
               duckdb=duckdb.__version__, catalog_size=8, catalog_sha256='0'*64,
               files=[['main/bonds/file.parquet', 3, 'a'*64]])
    with pytest.raises(ValueError):
        topton.validate(doc)
    topton.validate(doc, market=True)
    doc['database'] = 'moex_run36163'
    with pytest.raises(ValueError):
        topton.validate(doc, market=True)


def test_capture_exact_source_and_fail_on_corrupt_object(tmp_path):
    data = b'{"series": {}}'
    response = SimpleNamespace(content=data, headers={'Date': 'test', 'Set-Cookie': 'private'},
                               raise_for_status=lambda: None)
    options.capture_series(tmp_path, response)
    path = tmp_path/(hashlib.sha256(data).hexdigest()+'.json')
    assert path.read_bytes() == data
    receipt = json.loads(next(tmp_path.glob('*.receipt')).read_bytes())
    assert receipt['sha256'] == path.stem
    assert receipt['server_date'] == 'test' and 'private' not in str(receipt)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Corrupt'):
        options.capture_series(tmp_path, response)


def test_history_gate_and_archive_tamper(tmp_path):
    from deploy.topton.handoff_check import audit

    (tmp_path/'lake').mkdir()
    digest = hashlib.sha256(b'input').hexdigest()
    blob = tmp_path/'versions/vectorbt/objects'/digest[:2]/digest
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b'input')
    a, b = tmp_path/'source.json', tmp_path/'candidate.json'
    data = dict(snapshots=[1, 2, 4], version=4, pins=[1], tables={'stocks': [42]})
    for path in (a, b):
        path.write_text(json.dumps(data))
    assert not audit(a, b, tmp_path)['differences']
    b.write_text(json.dumps(dict(data, snapshots=[1, 4])))
    result = audit(a, b, tmp_path)
    assert result['differences'] == ['snapshots'] and result['missing'] == 1
    blob.write_bytes(b'bad')
    with pytest.raises(ValueError, match='Corrupt'):
        audit(a, b, tmp_path)


def test_comparison_preserves_qc_amounts():
    from deploy.topton.compare_shadow import normalized

    findings = [['perpetual_parameter_changed', 'CR', '1 -> 2; observed=2026-12-13 14:01:02.123+03:00; not effective date'],
                ['other', 'PIKK', 'review']]
    normalized(findings)
    assert findings == [['perpetual_parameter_changed', 'CR', '1 -> 2; observed=<timestamp>; not effective date'],
                        ['other', 'PIKK', 'review']]
