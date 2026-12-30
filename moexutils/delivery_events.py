"""Notify the existing deployment on completed producer artifacts. Windows worker only."""
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import requests

from moexutils.soyo_worker import API, BASE, ROOT


def markers():
    data = Path(os.environ.get("MOEX_DATA_ROOT", "F:/moex-data"))
    finance = Path(os.environ.get("MOEX_FINANCE_ROOT", ROOT.parent))
    portfolio = Path(os.environ.get("MOEX_PORTFOLIO_ROOT", "F:/data/rl/portfolio"))
    research = Path(os.environ.get("MOEX_RESEARCH_ROOT", "F:/Dropbox/marcel/research-program-2027"))
    futures = Path(os.environ.get("FUTURES_ANALYTICS_ROOT", finance/"futures-analytics"))/"outputs"
    return {
        finance/"moexutils/logs": "update.log",
        finance/"vectorbt/outputs/snapshots": "*/manifest.json",
        futures/"mxi-forward-v1/events": "*.json",
        futures/"mxi-paper-v2": "**/*.json",
        data/"reports/mxi-forward-input": "status.json",
        data/"observations/mxi-20261024/deliveries": "*/status.json",
        portfolio/"workspace": "refresh-status.json",
        research/"registry": "control-center.json",
        Path(os.environ["LOCALAPPDATA"])/"Quantviews/MoexBackup": "latest.json",
    }


def fingerprint(paths):
    """No paths, data or log text leave the worker."""
    stamps = []
    for i, (root, pattern) in enumerate(paths.items()):
        for path in sorted(root.glob(pattern)):
            if pattern == "update.log":
                from moexutils.control_center import log_runs
                last, _, _ = log_runs(path.read_text(encoding="utf-8-sig", errors="replace"))
                if last and not last["finished_at"]:
                    return None
                stamps.append((i, last))
            else:
                stat = path.stat()
                stamps.append((i, str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    if stamps:
        return hashlib.sha256(json.dumps(stamps, sort_keys=True).encode()).hexdigest()


def submit(key):
    with requests.Session() as session:
        session.trust_env = False
        r = session.get(API + "/deployments/name/financial-delivery/hourly", timeout=10)
        r.raise_for_status()
        d = r.json()
        if d["paused"] or d["work_pool_name"] != "moex-windows" or d["entrypoint"] != "moexutils/soyo_delivery.py:deliver":
            raise ValueError("Unexpected deployment")
        r = session.post(API + "/deployments/" + d["id"] + "/create_flow_run",
                         json={"idempotency_key": "owner-inputs-" + key}, timeout=10)
        r.raise_for_status()
        return r.json()["id"]


def status(event):
    with (BASE/"events.log").open("a", encoding="utf-8") as log:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), event, file=log)


def observe(root, pattern, signal):
    import win32file
    import pywintypes
    while True:
        try:
            # FILE_LIST_DIRECTORY, share read/write/delete, directory semantics.
            watch = root if root.is_dir() else root.parent
            handle = win32file.CreateFile(str(watch), 1, 7, None, 3, 0x02000000, None)
            try:
                while True:
                    changes = win32file.ReadDirectoryChangesW(handle, 32768, "/" in pattern, 0x19)
                    if not changes or watch != root or any(action in (1, 2, 3, 4, 5) and
                                          (Path(name).match(pattern) or (pattern == "**/*.json" and name.endswith(".json")))
                                          for action, name in changes):
                        signal.set()
                    if watch != root and root.is_dir():
                        break
            finally:
                handle.Close()
        except (OSError, pywintypes.error):
            status("watch unavailable " + pattern)
            time.sleep(300)


def listen(paths):
    dirty = threading.Event()
    for root, pattern in paths.items():
        threading.Thread(target=observe, args=(root, pattern, dirty), daemon=True).start()
    status("watching " + str(len(paths)))
    dirty.set()  # reconcile after startup, including changes while offline
    last = None
    while dirty.wait():
        dirty.clear()
        if dirty.wait(15):
            continue
        try:
            key = fingerprint(paths)
            if key and key != last:
                run = submit(key)
                status("requested " + run)
                last = key
        except (OSError, requests.RequestException, ValueError, KeyError) as exc:
            status(type(exc).__name__)
            time.sleep(60)
            dirty.set()


def start():
    threading.Thread(target=listen, args=(markers(),), daemon=True).start()
