import asyncio
import subprocess

from openevals.code.mypy import _analyze_with_mypy, _analyze_with_mypy_async, _parse_mypy_output


def test_parse_mypy_output_unix_error_fails():
    stdout = b"/tmp/tmp123.py:1: error: Incompatible return value type [return-value]\n"
    score, comment = _parse_mypy_output(stdout, returncode=1)
    assert score is False
    assert "Incompatible return value type" in comment


def test_parse_mypy_output_windows_drive_letter_path_fails():
    stdout = b"C:\\Users\\dev\\AppData\\Local\\Temp\\tmp123.py:4: error: Name 'x' is not defined [name-defined]\n"
    score, comment = _parse_mypy_output(stdout, returncode=1)
    assert score is False
    assert "Name 'x' is not defined" in comment


def test_parse_mypy_output_nonzero_exit_with_stderr_fails_closed():
    score, comment = _parse_mypy_output(
        b"",
        stderr=b"usage: mypy [options] files\nmypy: error: unrecognized arguments: --bogus-flag\n",
        returncode=2,
    )
    assert score is False
    assert "unrecognized arguments: --bogus-flag" in comment


def test_parse_mypy_output_clean_success():
    score, comment = _parse_mypy_output(b"Success: no issues found in 1 source file\n", returncode=0)
    assert score is True
    assert comment == ""


def test_analyze_with_mypy_sync_and_async_fail_closed_on_cli_error(monkeypatch):
    def _fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            args=["mypy"],
            returncode=2,
            stdout=b"",
            stderr=b"mypy: error: unrecognized arguments: --bad-flag",
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)
    score, comment = _analyze_with_mypy(output="x: int = 1\n", mypy_cli_args=["--bad-flag"])
    assert score is False
    assert "--bad-flag" in comment

    class _FakeProc:
        returncode = 2

        async def communicate(self):
            return b"", b"mypy: error: unrecognized arguments: --bad-flag"

    async def _fake_exec(*_args, **_kwargs):
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    score_a, comment_a = asyncio.run(
        _analyze_with_mypy_async(output="x: int = 1\n", mypy_cli_args=["--bad-flag"])
    )
    assert score_a is False
    assert "--bad-flag" in comment_a
