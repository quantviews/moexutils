"""Report redundant market restores. Never deletes or modifies files."""
import argparse
import hashlib
import json
import re
import shutil
import stat
import time
from pathlib import Path

PROTECTED = {37579, 38245, 38938, 38940, 39613, 39615, 40286, 40955}


def regular(root, name, directory=False):
    path = root / name
    if path.resolve(strict=True) != path or path.stat().st_dev != root.stat().st_dev:
        raise ValueError(name)
    mode = path.lstat().st_mode
    if not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)):
        raise ValueError(name)
    return path


def inspect(root, path):
    regular(root, path.name, True)
    if path.is_mount() or {p.name for p in path.iterdir()} & {
        "KEEP", "pending", "failed", "busy", "postmaster.pid"
    }:
        raise ValueError("hold")
    pg = regular(path, "pg", True)
    if "postmaster.pid" in {p.name for p in pg.iterdir()}:
        raise ValueError("running")
    regular(path, "data/moex/market/data", True)
    stage = regular(path, "data/moex/ops/stage", True)
    dump = regular(stage, "catalog.dump")
    if not dump.stat().st_size:
        raise ValueError("empty dump")
    actual = regular(path, "actual.json")
    raw = actual.read_bytes()
    receipt = json.loads(raw)
    if (not isinstance(receipt, dict) or type(receipt.get("version")) is not int
            or receipt["version"] <= 0 or not receipt.get("tables")
            or receipt != json.loads(regular(stage, "expected.json").read_bytes())):
        raise ValueError("unverified")
    return receipt["version"], hashlib.sha256(raw).hexdigest(), max(
        item.stat().st_mtime for item in (actual, path, dump)
    )


def report(root, holds=(), now=None):
    root = Path(root).absolute()
    if root.resolve(strict=True) != root:
        raise ValueError("Use a canonical directory")
    now = time.time() if now is None else now
    rows = []
    groups = {}
    for path in sorted(root.iterdir()):
        if not re.fullmatch(r"proof\.[A-Za-z0-9]{8}", path.name):
            continue
        row = dict(name=path.name, decision="hold")
        rows.append(row)
        try:
            version, checksum, modified = inspect(root, path)
        except (ValueError, OSError, RuntimeError, RecursionError):
            row["reason"] = "busy, protected or incomplete"
            continue
        row.update(version=version, receipt=checksum, age_hours=int((now-modified)//3600))
        groups.setdefault(version, []).append((modified, path.name, row))
    for version, items in groups.items():
        keeper = max(items)[1]
        for _, name, row in items:
            if version in PROTECTED or version in holds:
                row["reason"] = "incident or explicit hold"
            elif len({x["receipt"] for _, _, x in items}) != 1:
                row["reason"] = "different receipts"
            elif name == keeper:
                row["reason"] = "newest verified receipt for version"
            elif row["age_hours"] < 72:
                row["reason"] = "within 72 hours"
            else:
                row.update(decision="review", keeper=keeper,
                           reason="requires payload comparison, NAS restore, dependency review and approval")
    free = shutil.disk_usage(root).free
    return dict(mode="dry-run", free_bytes=free, low_space=free < 128 * 1024**3,
                above_budget=len(rows) > 8, copies=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--hold", type=int, action="append", default=[])
    args = parser.parse_args()
    print(json.dumps(report(args.root, args.hold), indent=2))
