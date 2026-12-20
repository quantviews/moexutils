import os
import threading
import time

import pytest

from moexutils import delivery_events as events


def test_only_completed_run(tmp_path):
    log = tmp_path/"update.log"
    log.write_text("===== start 12.12.2026  0:30:01,05\n")
    paths = {tmp_path: log.name}
    assert events.fingerprint(paths) is None
    with log.open("a") as f:
        f.write("===== exit 0 12.12.2026  0:47:46,13\n")
    key = events.fingerprint(paths)
    assert key and key == events.fingerprint(paths)
    (tmp_path/"other.json").touch()
    assert key == events.fingerprint(paths)
    paths[tmp_path] = "*.json"
    assert key != events.fingerprint(paths)


def test_submission(monkeypatch):
    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return dict(id="id", paused=False, work_pool_name="moex-windows",
                        entrypoint="moexutils/soyo_delivery.py:deliver")

    monkeypatch.setattr(events.requests.Session, "get", lambda *a, **k: Response())

    def post(self, url, json, timeout):
        calls.append((url, json))
        return Response()

    monkeypatch.setattr(events.requests.Session, "post", post)
    for _ in range(2):
        assert events.submit("abcd") == "id"
    assert calls[0] == calls[1]
    assert calls[0][1] == {"idempotency_key": "owner-inputs-abcd"}


@pytest.mark.skipif(os.name != "nt", reason="Windows notification")
def test_windows_rename(tmp_path, monkeypatch):
    pytest.importorskip("win32file")
    monkeypatch.setattr(events, "status", lambda *a: None)
    signal = threading.Event()
    threading.Thread(target=events.observe, args=(tmp_path, "marker.json", signal), daemon=True).start()
    time.sleep(0.5)
    src = tmp_path/"tmp"
    src.write_text("ok")
    assert not signal.wait(0.3)
    src.replace(tmp_path/"marker.json")
    assert signal.wait(5)
