from hashlib import sha256
import json
import pytest
from moexutils.dividend_vintages import as_of, record

T = "2026-01-03T00:00:00Z"


def test_cutoff_conflict_and_withdrawal(tmp_path):
    path = tmp_path / "test.sqlite"
    item = dict(ticker="A", closing_date="2025-01-01", amount_rub="1", source="https://issuer")
    def add(rows, at=T):
        raw = json.dumps(dict(accepted=rows, manifest_sha256="a"*64)).encode()
        return record(path, raw, sha256(raw).hexdigest(), at)
    assert add([item]) == add([item]) == 1
    with pytest.raises(ValueError):
        add([])
    with pytest.raises(LookupError):
        as_of(path, "2026-01-03T02:59:59+03:00")
    with pytest.raises(ValueError):
        as_of(path, T)
    assert as_of(path, T, require_publication=False)[0]["amount_rub"] == "1"
    with pytest.raises(ValueError):
        add([item], "2026-01-02T00:00:00Z")
    with pytest.raises(ValueError):
        add([item], "2026-01-04")
    dated = dict(item, amount_rub="2", source_sha256="b"*64, published_at=T)
    add([dated], "2026-01-04T00:00:00Z")
    add([], "2026-01-05T00:00:00Z")
    assert as_of(path, "2026-01-04T12:00:00Z")[0]["amount_rub"] == "2"
    assert not as_of(path, "2026-01-05T00:00:00Z")
