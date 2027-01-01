"""Private append-only evidence of successful ISS response bodies, without credentials."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import parse_qsl, urlsplit
from uuid import uuid4


def now():
    return datetime.now(timezone.utc)


def put(path, data):
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        try:
            os.link(f.name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError("Changed ISS evidence")
    finally:
        Path(f.name).unlink()


def capture(root, response, started):
    received = now()
    url = urlsplit(response.url)
    if (url.scheme != "https" or url.hostname != "iss.moex.com" or not url.path.startswith("/iss/")
            or response.status_code != 200 or not url.path.endswith(".json")):
        return None
    raw = response.content
    if not raw.lstrip().startswith(b"{"):
        return None
    if started.tzinfo is None or received < started:
        raise ValueError("Invalid acquisition clock")
    allowed = {"date","from","till","start","limit","iss.only","iss.meta","history.columns"}
    params = sorted((k,v) for k,v in parse_qsl(url.query) if k in allowed)
    key = sha256(raw).hexdigest()
    put(root/"objects"/key[:2]/key, raw)
    record = dict(schema=1, path=url.path, params=params, started=started.isoformat(),
                  received=received.isoformat(), body=key, size=len(raw),
                  publication_time=None, historical_use=False)
    payload = json.dumps(record, sort_keys=True).encode()
    name = uuid4().hex + "-" + sha256(payload).hexdigest() + ".json"
    path = root/"receipts"/str(received.date())/name
    put(path,payload)
    return path


def verify(root, path):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != path.stem.split("-")[-1]:
        raise ValueError("Changed ISS receipt")
    row = json.loads(payload)
    key = row["body"]
    if len(key)!=64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid body id")
    raw = (root/"objects"/key[:2]/key).read_bytes()
    if len(raw)!=row["size"] or sha256(raw).hexdigest()!=key:
        raise ValueError("Changed ISS response")
    return row
