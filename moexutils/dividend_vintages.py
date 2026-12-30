"""Append-only observations of complete reviewed dividend overlays, independent of price history."""
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
import re
import sqlite3


def instant(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("Timezone required")
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")


def extract(raw, expected, observed):
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Receipt digest mismatch")
    receipt = json.loads(raw)
    if not re.fullmatch("[0-9a-f]{64}", receipt["manifest_sha256"]):
        raise ValueError("Invalid reserve")
    rows = {}
    for kind in ("accepted", "corrections"):
        for item in receipt.get(kind, []):
            correction = kind == "corrections"
            ticker = item["ticker"]
            day = datetime.strptime(item["closing_date"], "%Y-%m-%d").date().isoformat()
            amount = Decimal(item["dividend_value" if correction else "amount_rub"])
            source = item["source_url" if correction else "source"]
            if (not re.fullmatch("[A-Z0-9]+", ticker) or (ticker, day) in rows
                    or not amount.is_finite() or amount <= 0 or not source.startswith("https://")
                    or correction and (item["status"] != "approved" or item["currency"] != "RUB")):
                raise ValueError("Invalid or duplicate revision")
            published = item.get("published_at")
            if published is not None:
                published = instant(published)
                if published > observed or not re.fullmatch("[0-9a-f]{64}", item["source_sha256"]):
                    raise ValueError("Invalid publication evidence")
            rows[ticker, day] = dict(ticker=ticker, closing_date=day, amount_rub=str(amount),
                                     kind=kind, source=source, published_at=published,
                                     observed_at=observed, receipt=expected)
    return list(rows.values())


def record(path, raw, expected, observed_at):
    """Import a trusted capture timestamp. A retry must reproduce the complete receipt."""
    observed = instant(observed_at)
    rows = extract(raw, expected, observed)
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS vintages (observed TEXT PRIMARY KEY, digest TEXT, receipt BLOB)")
            old = db.execute("SELECT digest,receipt FROM vintages WHERE observed=?", (observed,)).fetchone()
            if old:
                if old != (expected, raw):
                    raise ValueError("Conflicting capture")
            else:
                last = db.execute("SELECT max(observed) FROM vintages").fetchone()[0]
                if last and observed <= last:
                    raise ValueError("Out of order capture")
                db.execute("INSERT INTO vintages VALUES (?,?,?)", (observed, expected, raw))
    finally:
        db.close()
    return len(rows)


def as_of(path, cutoff, *, require_publication=True):
    """Select one full overlay, including withdrawals. Never fall back to superseded events."""
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        row = db.execute("SELECT observed,digest,receipt FROM vintages WHERE observed <= ? "
                         "ORDER BY observed DESC LIMIT 1", (instant(cutoff),)).fetchone()
    finally:
        db.close()
    if row is None:
        raise LookupError("No capture by cutoff")
    observed, digest, raw = row
    events = extract(raw, digest, observed)
    if require_publication and any(e["published_at"] is None for e in events):
        raise ValueError("Unverified publication history")
    return events
