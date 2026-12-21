import json

import pytest

from deploy.topton.shadow_dividends import build, sha


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "reserve"
    finance = tmp_path / "finance"
    rid = "20261221T074149Z-ee10830f81b2"
    src = root / rid
    meta = finance / "moexutils/metadata"
    data = finance / "dividends/data"
    for folder in (meta, data, src / "reference"):
        folder.mkdir(parents=True)
    for folder in (data, src / "reference"):
        (folder / "ABC.csv").write_text("closing_date,year,period_type,dividend_value\n2025-01-02,2024,Q4,9")
    for path in (meta / "dividend_supplements.csv", src / "supplements.csv"):
        path.write_text("ticker,closing_date\nABC,2026-03-01\n")
    for path in (src / "splits.csv", meta / "splits.csv"):
        path.write_text("ticker,date,ratio,kind\n")
    entries = [dict(ticker="ABC", closing_date=d, amount_rub="12", status="new")
               for d in ("2026-02-01", "2026-03-01", "2025-01-02")]
    (src / "additions.json").write_text(json.dumps(entries))
    hashes = {p.relative_to(src).as_posix(): sha(p) for p in src.rglob("*") if p.is_file()}
    manifest = src / "manifest.json"
    manifest.write_text(json.dumps(dict(kind="calendar-evidence", schema=1, files=hashes,
                                        run_id=rid, asof="2026-12-21")))
    review = dict(run_id=rid, manifest_sha256=sha(manifest),
                  accepted=[dict(entries[0], source="https://example.org/issuer")])
    return root, finance, tmp_path, review


def test_isolated_reviewed_projection(release):
    root, finance, run, review = release
    (root / "review.json").write_text(json.dumps(review))
    build(root, finance, run)
    assert (run / "dividends/ABC.csv").read_text().splitlines()[-1] == "2026-02-01,,,12"
    assert (finance / "dividends/data/ABC.csv").read_text().endswith("Q4,9")


@pytest.mark.parametrize("error", ["repeat", "existing", "supplement", "amount", "tamper", "reference"])
def test_invalid_reserve_cannot_start_update(release, error):
    root, finance, run, review = release
    item = review["accepted"][0]
    if error == "repeat":
        review["accepted"].append(item)
    elif error == "existing":
        item["closing_date"] = "2025-01-02"
    elif error == "supplement":
        item["closing_date"] = "2026-03-01"
    elif error == "amount":
        item["amount_rub"] = "99"
    elif error == "tamper":
        (root / review["run_id"] / "additions.json").write_text("[]")
    else:
        (finance / "dividends/data/ABC.csv").write_text("changed")
    (root / "review.json").write_text(json.dumps(review))
    with pytest.raises(ValueError):
        build(root, finance, run)
    assert not (run / "dividend-input.json").exists()
