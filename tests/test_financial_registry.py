"""The delivery must not pick up a local Infrastructure worktree or reserialize it."""
from types import SimpleNamespace

import pytest

from scripts import publish_financial_control_center as publisher


def test_pinned_inventory(monkeypatch, tmp_path):
    sha = "a" * 40
    calls = []
    raw = b'[{"id":"test"}]\r\n'

    def fetch(args, **kw):
        calls.append(args[-1])
        return SimpleNamespace(stdout=(b'{"object":{"sha":"' + sha.encode() + b'"}}'
                                      if len(calls) == 1 else raw))

    monkeypatch.setattr(publisher.subprocess, "run", fetch)
    publisher.inventory_at_main(tmp_path)
    assert len(calls) == 3
    for i, name in enumerate(("projects.yaml", "datasets.yaml"), 1):
        assert calls[i].endswith("inventory/" + name + "?ref=" + sha)
        assert (tmp_path/name).read_bytes() == raw


def test_missing_inventory_stops_publication(monkeypatch, tmp_path):
    replies = iter([b'{"object":{"sha":"' + b'a'*40 + b'"}}', b'[]'])
    monkeypatch.setattr(publisher.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=next(replies)))
    with pytest.raises(ValueError):
        publisher.inventory_at_main(tmp_path)
    assert not list(tmp_path.iterdir())
