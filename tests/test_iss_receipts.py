from types import SimpleNamespace
import requests
import pytest
from moexutils import iss, iss_receipts


def test_response_versions_and_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("MOEX_ISS_RECEIPTS", str(tmp_path))
    result = SimpleNamespace(status_code=200,content=b'{"a":1}',
        url="https://iss.moex.com/iss/history/x.json?token=secret&start=0")
    monkeypatch.setattr(requests.Session,"request",lambda *a,**k:result)
    with iss.make_session() as s:
        for i in [1,1,2]:
            result.content = ('{"a":%s}'%i).encode()
            s.get(result.url)
        result.content=b"<html>not entitled</html>"
        s.get(result.url)
    paths=list((tmp_path/"receipts").glob("*/*.json"))
    assert len(paths)==3 and len(list((tmp_path/"objects").glob("*/*")))==2
    for p in paths:
        row=iss_receipts.verify(tmp_path,p)
        assert "secret" not in p.read_text() and row["received"]>=row["started"]
        assert row["publication_time"] is None and not row["historical_use"]
    paths[0].write_bytes(b"{}")
    with pytest.raises(ValueError):
        iss_receipts.verify(tmp_path,paths[0])
