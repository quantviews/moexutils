import importlib.util
import json
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "deploy/topton/proof_retention.py"
spec = importlib.util.spec_from_file_location("proof_retention", MODULE)
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


def make(root, name, version=36212):
    path = root / ("proof." + name)
    stage = path / "data/moex/ops/stage"
    stage.mkdir(parents=True)
    (path / "pg").mkdir()
    (path / "data/moex/market/data").mkdir(parents=True)
    (stage / "catalog.dump").write_bytes(b"dump")
    for f in [stage / "expected.json", path / "actual.json"]:
        f.write_text(json.dumps(dict(version=version, tables={"stocks": 1})))
    return path


def test_review_only(tmp_path):
    make(tmp_path, "aaaa1111")
    make(tmp_path, "bbbb2222")
    (tmp_path / "market").mkdir()
    before = sorted(tmp_path.rglob("*"))
    old = policy.report(tmp_path, now=4000000000)
    assert old["mode"] == "dry-run"
    assert sorted(x["decision"] for x in old["copies"]) == ["hold", "review"]
    for result in [policy.report(tmp_path), policy.report(tmp_path, [36212], 4000000000)]:
        assert all(x["decision"] == "hold" for x in result["copies"])
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("flag", ["KEEP", "pg/postmaster.pid", "actual.json",
                                 "data/moex/ops/stage/catalog.dump", "pending"])
def test_failed_or_running_never_counts_as_keeper(tmp_path, flag):
    make(tmp_path, "aaaa1111")
    (make(tmp_path, "bbbb2222") / flag).write_bytes(b"")
    assert all(x["decision"] == "hold" for x in policy.report(tmp_path, now=4000000000)["copies"])


def test_incident(tmp_path):
    for name in ("aaaa1111", "bbbb2222"):
        make(tmp_path, name, 40286)
    assert all(x["decision"] == "hold" for x in policy.report(tmp_path, now=4000000000)["copies"])
