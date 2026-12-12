import pytest

pytest.importorskip('prefect')
from moexutils import soyo_nightly as check
from moexutils import nightly_cutover as live

LOG = """===== start 12.12.2026  0:30:01,05
=== 1. MOEX ===
===== exit 0 12.12.2026  0:47:46,13
"""


def test_latest_only():
    assert check.evidence(LOG)[1] == ('1',)
    for bad in (LOG.replace('exit 0', 'exit 1'), LOG.split('===== exit')[0],
                LOG.replace('MOEX', 'пропуск')):
        with pytest.raises(RuntimeError):
            check.evidence(LOG + bad)
    with pytest.raises(RuntimeError):
        check.verify_stage.fn(('1', '3'), ('1', '2'))


def test_cutover_closed(monkeypatch):
    with pytest.raises(RuntimeError, match='approved'):
        live.nightly.fn()
    monkeypatch.setattr(live, 'inspect_inputs', lambda: None)

    def refuse(argv, **kwargs):
        assert argv[0] == 'powershell.exe' and 'Settings.Enabled' in argv[-1]
        raise live.subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(live.subprocess, 'run', refuse)
    with pytest.raises(live.subprocess.CalledProcessError):
        live.nightly.fn(True)
