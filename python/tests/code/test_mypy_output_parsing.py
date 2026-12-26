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


# Output formats that differ from mypy's default text output (see review on #355).
OUTPUT_FORMAT_ARGS = [
    [],
    ["--show-column-numbers"],
    ["--show-error-end"],
    ["--output=json"],
    ["--output", "json"],
]


@pytest.mark.parametrize("format_args", OUTPUT_FORMAT_ARGS)
def test_evaluator_detects_type_errors_in_every_output_format(format_args):
    evaluator = create_mypy_evaluator(mypy_cli_args=["--no-incremental", *format_args])
    bad = evaluator(outputs='x: int = "a"\n')
    assert bad["score"] is False
    assert "Incompatible types" in bad["comment"]
    assert evaluator(outputs="x: int = 1\n")["score"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("format_args", OUTPUT_FORMAT_ARGS)
async def test_async_evaluator_detects_type_errors_in_every_output_format(format_args):
    evaluator = create_async_mypy_evaluator(
        mypy_cli_args=["--no-incremental", *format_args]
    )
    bad = await evaluator(outputs='x: int = "a"\n')
    assert bad["score"] is False
    assert "Incompatible types" in bad["comment"]
    assert (await evaluator(outputs="x: int = 1\n"))["score"] is True


def test_show_error_end_type_error_fails():
    stdout = (
        b"/tmp/tmpabc.py:1:10:1:12: error: Incompatible types in assignment "
        b'(expression has type "str", variable has type "int")  [assignment]\n'
        b"Found 1 error in 1 file (checked 1 source file)\n"
    )
    score, comment = _parse_mypy_output(stdout, b"", 1)
    assert score is False
    assert "Incompatible types" in comment
    assert "Mypy failed" not in comment


def test_windows_drive_letter_show_error_end_type_error_fails():
    stdout = (
        rb"C:\Users\dev\AppData\Local\Temp\tmp123.py:1:10:1:12: error: "
        rb"Incompatible types in assignment"
        b"\nFound 1 error in 1 file (checked 1 source file)\n"
    )
    score, comment = _parse_mypy_output(stdout, b"", 1)
    assert score is False
    assert "Incompatible types" in comment
    assert "Mypy failed" not in comment


def test_json_type_error_fails():
    stdout = (
        b'{"file": "/tmp/tmpabc.py", "line": 1, "column": 9, "end_line": 1, '
        b'"end_column": 12, "message": "Incompatible types in assignment '
        b'(expression has type \\"str\\", variable has type \\"int\\")", '
        b'"hint": null, "code": "assignment", "severity": "error"}\n'
    )
    score, comment = _parse_mypy_output(stdout, b"", 1)
    assert score is False
    assert "Incompatible types" in comment
    assert "Mypy failed" not in comment


def test_unrecognised_output_with_nonzero_exit_fails_closed():
    score, comment = _parse_mypy_output(b"some unexpected output\n", b"", 1)
    assert score is False
    assert "some unexpected output" in comment


@pytest.mark.parametrize("format_args", OUTPUT_FORMAT_ARGS)
def test_evaluator_fails_on_syntax_errors(format_args):
    # Syntax errors make mypy exit 2 ("errors prevented further checking").
    evaluator = create_mypy_evaluator(mypy_cli_args=["--no-incremental", *format_args])
    assert evaluator(outputs="def f(:\n")["score"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("format_args", OUTPUT_FORMAT_ARGS)
async def test_async_evaluator_fails_on_syntax_errors(format_args):
    evaluator = create_async_mypy_evaluator(
        mypy_cli_args=["--no-incremental", *format_args]
    )
    assert (await evaluator(outputs="def f(:\n"))["score"] is False
