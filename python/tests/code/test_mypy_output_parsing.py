import pytest

from openevals.code.mypy import (
    _parse_mypy_output,
    create_async_mypy_evaluator,
    create_mypy_evaluator,
)


def test_unix_type_error_fails():
    stdout = (
        b"/tmp/tmpabc.py:1: error: Incompatible types in assignment "
        b'(expression has type "str", variable has type "int")  [assignment]\n'
        b"Found 1 error in 1 file (checked 1 source file)\n"
    )
    score, comment = _parse_mypy_output(stdout, b"", 1)
    assert score is False
    assert "Incompatible types" in comment


def test_windows_drive_letter_type_error_fails():
    stdout = (
        rb"C:\Users\dev\AppData\Local\Temp\tmp123.py:1: error: Incompatible types"
        b"\nFound 1 error in 1 file (checked 1 source file)\n"
    )
    score, comment = _parse_mypy_output(stdout, b"", 1)
    assert score is False
    assert "Incompatible types" in comment


def test_clean_run_passes():
    score, comment = _parse_mypy_output(
        b"Success: no issues found in 1 source file\n", b"", 0
    )
    assert score is True
    assert comment == ""


def test_mypy_cli_failure_fails_closed():
    stderr = b"usage: mypy [-h]\nmypy: error: unrecognized arguments: --bogus-flag\n"
    score, comment = _parse_mypy_output(b"", stderr, 2)
    assert score is False
    assert "unrecognized arguments" in comment


def test_evaluator_reports_bad_mypy_arguments_as_failure():
    evaluator = create_mypy_evaluator(
        mypy_cli_args=["--no-incremental", "--bogus-flag"]
    )
    result = evaluator(outputs="x: int = 1\n")
    assert result["score"] is False


@pytest.mark.asyncio
async def test_async_evaluator_reports_bad_mypy_arguments_as_failure():
    evaluator = create_async_mypy_evaluator(
        mypy_cli_args=["--no-incremental", "--bogus-flag"]
    )
    result = await evaluator(outputs="x: int = 1\n")
    assert result["score"] is False


def test_evaluator_still_detects_real_type_errors():
    evaluator = create_mypy_evaluator()
    assert evaluator(outputs='x: int = "a"\n')["score"] is False
    assert evaluator(outputs="x: int = 1\n")["score"] is True
