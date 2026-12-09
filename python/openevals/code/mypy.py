import asyncio
import json
import re
import subprocess
import tempfile
import os

from typing import Optional, Callable, Any, Union, Literal, Awaitable, Tuple

from openevals.code.llm import (
    _create_base_code_evaluator,
    _create_async_base_code_evaluator,
)
from openevals.types import SimpleEvaluator, SimpleAsyncEvaluator

from langchain_core.language_models.chat_models import BaseChatModel


# mypy text diagnostic lines: "<path>.py[i]:<line>[:<col>[:<end_line>:<end_col>]]:
# error|warning|note: ...". The column and end position are only printed with
# --show-column-numbers / --show-error-end. The optional leading "<letter>:"
# allows Windows paths with a drive letter.
_MYPY_DIAGNOSTIC_RE = re.compile(
    r"^(?:[A-Za-z]:)?[^:\r\n]*\.pyi?:\d+(?::\d+(?::\d+:\d+)?)?:"
    r" (?:error|warning|note):"
)


def _is_json_diagnostic(line: str) -> bool:
    # mypy --output=json prints one JSON object per diagnostic.
    if not line.startswith("{"):
        return False
    try:
        diagnostic = json.loads(line)
    except ValueError:
        return False
    return (
        isinstance(diagnostic, dict)
        and "severity" in diagnostic
        and "message" in diagnostic
    )


def _parse_mypy_output(
    stdout: bytes,
    stderr: bytes = b"",
    returncode: Optional[int] = None,
) -> Tuple[bool, str]:
    # Parse the output - mypy gives line-by-line error messages
    diagnostics = []
    for line in stdout.decode(errors="replace").split("\n"):
        stripped = line.strip()
        if _MYPY_DIAGNOSTIC_RE.match(stripped) or _is_json_diagnostic(stripped):
            diagnostics.append(f"python_file.py:{stripped}")
    if diagnostics:
        return (False, "\n".join(diagnostics))
    # No diagnostics were recognised. mypy exits 0 when it is happy with the code
    # and nonzero when it reports errors (1) or fails itself (2: bad arguments,
    # internal error). Any nonzero exit with unrecognised output therefore means
    # either type errors printed in an unknown format or a mypy failure, so fail
    # closed instead of passing.
    stderr_text = stderr.decode(errors="replace").strip()
    if returncode not in (None, 0) or (returncode != 0 and stderr_text):
        detail = stderr_text or stdout.decode(errors="replace").strip()
        return (False, f"Mypy failed (exit code {returncode}): {detail}".rstrip())
    return (True, "")


def _analyze_with_mypy(
    *,
    output: str,
    mypy_cli_args: list[str],
) -> Tuple[bool, str]:
    # Create a temporary file
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as temp:
        temp.write(output)
        temp_path = temp.name

    try:
        # Run mypy with specific flags
        result = subprocess.run(
            [
                "mypy",
                *mypy_cli_args,
                temp_path,
            ],
            capture_output=True,
        )
        return _parse_mypy_output(result.stdout, result.stderr, result.returncode)

    finally:
        # Clean up
        os.unlink(temp_path)


async def _analyze_with_mypy_async(
    *,
    output: str,
    mypy_cli_args: list[str],
) -> Tuple[bool, str]:
    # Create a temporary file
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as temp:
        temp.write(output)
        temp_path = temp.name

    try:
        # Run mypy with specific flags asynchronously
        process = await asyncio.create_subprocess_exec(
            "mypy",
            *(mypy_cli_args or []),
            temp_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()

        return _parse_mypy_output(stdout, stderr, process.returncode)

    finally:
        # Clean up
        os.unlink(temp_path)


def create_mypy_evaluator(
    *,
    mypy_cli_args: list[str] = [
        "--no-incremental",
        "--disallow-untyped-calls",
        "--disallow-incomplete-defs",
        "--ignore-missing-imports",
    ],
    code_extraction_strategy: Literal["none", "llm", "markdown_code_blocks"] = "none",
    code_extractor: Optional[Callable[[Any], str]] = None,
    client: Optional[BaseChatModel] = None,
    model: Optional[str] = None,
) -> SimpleEvaluator:
    """Create an evaluator that checks Python code with mypy.

    This function creates an evaluator that runs mypy on Python code
    to check for type errors and other issues. It supports different strategies
    for extracting code from the input.

    Args:
        mypy_cli_args: Command line arguments to pass to mypy. Defaults to a set of
            common type checking flags.
        code_extraction_strategy: Strategy for extracting code from the input.
            Options are:
            - "none": Use the input as-is
            - "llm": Use an LLM to extract code (requires client or model)
            - "markdown_code_blocks": Extract code from markdown code blocks
        code_extractor: Optional custom function to extract code from the input.
        client: LLM client to use for code extraction if strategy is "llm".
        model: Model identifier to use for code extraction if strategy is "llm".

    Returns:
        An evaluator function that runs mypy on the input code.

    Raises:
        ValueError: If client or model is provided with a code_extraction_strategy
            other than "llm".
    """
    if code_extraction_strategy != "llm" and (client or model):
        raise ValueError(
            "client and model may only be passed if code_extraction_strategy is 'llm'"
        )

    def _scorer(
        *,
        outputs: str,
        **kwargs,
    ):
        return _analyze_with_mypy(
            output=outputs,
            mypy_cli_args=mypy_cli_args,
        )

    return _create_base_code_evaluator(
        model=model,
        client=client,
        run_name="mypy_evaluator",
        feedback_key="mypy_succeeded",
        scorer=_scorer,
        code_extraction_strategy=code_extraction_strategy,
        code_extractor=code_extractor,
    )


def create_async_mypy_evaluator(
    *,
    mypy_cli_args: list[str] = [
        "--no-incremental",
        "--disallow-untyped-calls",
        "--disallow-incomplete-defs",
        "--ignore-missing-imports",
    ],
    code_extraction_strategy: Literal["none", "llm", "markdown_code_blocks"] = "none",
    code_extractor: Optional[Callable[[Any], Union[str, Awaitable[str]]]] = None,
    client: Optional[BaseChatModel] = None,
    model: Optional[str] = None,
) -> SimpleAsyncEvaluator:
    """Create an asynchronous evaluator that checks Python code with mypy.

    This function creates an asynchronous evaluator that runs mypy on Python code
    to check for type errors and other issues. It supports different strategies
    for extracting code from the input.

    Args:
        mypy_cli_args: Command line arguments to pass to mypy. Defaults to a set of
            common type checking flags.
        code_extraction_strategy: Strategy for extracting code from the input.
            Options are:
            - "none": Use the input as-is
            - "llm": Use an LLM to extract code (requires client or model)
            - "markdown_code_blocks": Extract code from markdown code blocks
        code_extractor: Optional custom function to extract code from the input.
        client: LLM client to use for code extraction if strategy is "llm".
        model: Model identifier to use for code extraction if strategy is "llm".

    Returns:
        An asynchronous evaluator function that runs mypy on the input code.

    Raises:
        ValueError: If client or model is provided with a code_extraction_strategy
            other than "llm".
    """
    if code_extraction_strategy != "llm" and (client or model):
        raise ValueError(
            "client and model may only be passed if code_extraction_strategy is 'llm'"
        )

    async def _scorer(
        *,
        outputs: str,
        **kwargs,
    ):
        return await _analyze_with_mypy_async(
            output=outputs,
            mypy_cli_args=mypy_cli_args,
        )

    return _create_async_base_code_evaluator(
        model=model,
        client=client,
        run_name="mypy_check",
        feedback_key="mypy_succeeded",
        scorer=_scorer,
        code_extraction_strategy=code_extraction_strategy,
        code_extractor=code_extractor,
    )
