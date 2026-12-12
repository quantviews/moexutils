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
    monkeypatch.setattr(live.sys, 'platform', 'win32')

    def refuse(argv, **kwargs):
        assert argv[0] == 'powershell.exe' and 'Settings.Enabled' in argv[-1]
        raise live.subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(live.subprocess, 'run', refuse)
    with pytest.raises(live.subprocess.CalledProcessError):
        live.nightly.fn(True)


def test_linux_requires_handoff(tmp_path, monkeypatch):
    monkeypatch.setattr(live.sys, 'platform', 'linux')
    monkeypatch.setenv('MOEX_DATA_ROOT', str(tmp_path))
    marker = tmp_path/'nightly-writer'
    with pytest.raises(FileNotFoundError):
        live.guard_writer()
    marker.write_text('other-host')
    with pytest.raises(RuntimeError):
        live.guard_writer()
    marker.write_text(live.socket.gethostname())
    live.guard_writer()


def test_portable_runner_preserves_exit_code(tmp_path):
    script = tmp_path/'update_data.py'
    script.write_text('raise SystemExit(7)')
    log = tmp_path/'logs/update.log'
    with pytest.raises(RuntimeError):
        live.run_update(log, tmp_path)
    assert check.log_runs(log.read_text())[0]['exit_code'] == 7
    script.write_text('print("OK")')
    live.run_update(log, tmp_path)
    assert check.log_runs(log.read_text())[0]['status'] == 'success'
