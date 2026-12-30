"""Materialize only issuer-reviewed additions for a single shadow refresh."""
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def correct_projection(output, change, occupied):
    """Replace one reviewed row of the staged CSV, preserving the frozen reference."""
    ticker, day = change["ticker"], change["closing_date"]
    key = ticker, day
    if (not re.fullmatch("[A-Z0-9]+", ticker) or key in occupied
            or change["currency"] != "RUB" or change["status"] != "approved"
            or not change["source_url"].startswith("https://")
            or not re.fullmatch("[0-9a-f]{64}", change["source_sha256"])):
        raise ValueError(f"Unverified correction {key}")
    path = output / (ticker + ".csv")
    if sha(path) != change["before_sha256"]:
        raise ValueError(f"Changed reference {key}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    matches = [r for r in rows if r and r[0] == day]
    if len(matches) != 1 or len(matches[0]) != 4:
        raise ValueError(f"Ambiguous correction {key}")
    row = matches[0]
    value = Decimal(change["dividend_value"])
    if (row[1:3] != [str(change["year"]), change["previous_period_type"]]
            or Decimal(row[3]) != Decimal(change["previous_value"])
            or not value.is_finite() or value <= 0):
        raise ValueError(f"Unexpected correction input {key}")
    row[2:] = [change["period_type"], change["dividend_value"]]
    ending = "\r\n" if b"\r\n" in path.read_bytes() else "\n"
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator=ending).writerows(rows)
    if sha(path) != change["after_sha256"]:
        raise ValueError(f"Unexpected correction output {key}")
    occupied.add(key)


def build(root, finance, run):
    review = read(root / "review.json")
    rid = review["run_id"]
    if not re.fullmatch(r"\d{8}T\d{6}Z-[a-f0-9]{12}", rid):
        raise ValueError("Invalid reviewed version")
    source = root / rid
    manifest = source / "manifest.json"
    if sha(manifest) != review["manifest_sha256"]:
        raise ValueError("Reserve manifest changed")
    meta = read(manifest)
    if meta["kind"] != "calendar-evidence" or meta["run_id"] != rid or meta["schema"] != 1:
        raise ValueError("Incompatible reserve")
    hashes = {p.relative_to(source).as_posix(): sha(p) for p in source.rglob("*")
              if p.is_file() and p != manifest}
    if hashes != meta["files"]:
        raise ValueError("Reserve checksum mismatch")
    data = finance / "dividends/data"
    metadata = finance / "moexutils/metadata"
    if ({p.name: sha(p) for p in data.glob("*.csv")} !=
            {p.name: sha(p) for p in (source / "reference").glob("*.csv")} or
            sha(metadata / "splits.csv") != hashes["splits.csv"] or
            sha(metadata / "dividend_supplements.csv") != hashes["supplements.csv"]):
        raise ValueError("Review changed dividend inputs")
    additions = read(source / "additions.json")
    candidates = {(x["ticker"], x["closing_date"]): Decimal(x["amount_rub"]) for x in additions}
    if len(candidates) != len(additions) or not review["accepted"]:
        raise ValueError("Duplicate or empty selection")
    output = run / "dividends"
    output.mkdir()
    for path in (source / "reference").glob("*.csv"):
        shutil.copyfile(path, output / path.name)
    with (source / "supplements.csv").open(encoding="utf-8-sig") as f:
        occupied = {(r["ticker"], r["closing_date"]) for r in csv.DictReader(f)}
    for change in review.get("corrections", []):
        correct_projection(output, change, occupied)
    for event in review["accepted"]:
        ticker, day = event["ticker"], event["closing_date"]
        value = Decimal(event["amount_rub"])
        key = ticker, day
        if (not re.fullmatch("[A-Z0-9]+", ticker) or not value.is_finite() or value <= 0
                or candidates.get(key) != value or not event["source"].startswith("https://")
                or date.fromisoformat(day) > date.fromisoformat(meta["asof"])):
            raise ValueError(f"Unverified dividend {key}")
        path = output / (ticker + ".csv")
        with path.open(encoding="utf-8-sig") as f:
            rows = csv.DictReader(f)
            if rows.fieldnames != ["closing_date", "year", "period_type", "dividend_value"]:
                raise ValueError("Unexpected dividend schema")
            if key in occupied or any(r["closing_date"] == day for r in rows):
                raise ValueError(f"Duplicate dividend {key}")
        occupied.add(key)
        newline = path.read_bytes().endswith(b"\n")
        with path.open("a", encoding="utf-8", newline="") as f:
            if not newline:
                f.write("\n")
            csv.writer(f).writerow([day, "", "", str(value)])
    receipt = {**review, "files": {p.name: sha(p) for p in output.glob("*.csv")}}
    path = run / "dividend-input.json"
    path.write_text(json.dumps(receipt, sort_keys=True))
    if ledger := os.environ.get("MOEX_SHADOW_DIVIDEND_LEDGER"):
        from datetime import datetime, timezone
        from moexutils.dividend_vintages import record

        record(Path(ledger), path.read_bytes(), sha(path), datetime.now(timezone.utc).isoformat())


if __name__ == "__main__":
    build(*(Path(p) for p in sys.argv[1:]))
