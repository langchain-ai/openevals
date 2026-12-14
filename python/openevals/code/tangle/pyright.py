import json
from typing import Any, Callable, Literal, Optional

from langchain_core.language_models.chat_models import BaseChatModel

from openevals.code.base import (
    _create_async_base_code_evaluator,
    _create_base_code_evaluator,
)
from openevals.code.e2b.sandbox.files import E2B_COMMAND, PYTHON_EVALUATOR_SEPARATOR
from openevals.code.tangle.execution import DEFAULT_PROJECT_DIRECTORY, _exec_options
from openevals.types import SimpleAsyncEvaluator, SimpleEvaluator


def _parse(stdout: str, stderr: str):
    if PYTHON_EVALUATOR_SEPARATOR in stdout:
        parsed_result = json.loads(stdout.split(PYTHON_EVALUATOR_SEPARATOR)[1])
        return (parsed_result[0], parsed_result[1])
    return False, f"{stdout}{stderr}"


def create_tangle_pyright_evaluator(
    *,
    sandbox: Any,
    sandbox_project_directory: Optional[str] = None,
    code_extraction_strategy: Literal["none", "llm", "markdown_code_blocks"] = "none",
    code_extractor: Optional[Callable[[Any], str]] = None,
    model: Optional[str] = None,
    client: Optional[BaseChatModel] = None,
) -> SimpleEvaluator:
    """Creates an evaluator that type-checks Python code with Pyright in a Tangle sandbox.
    Takes the same arguments as `create_e2b_pyright_evaluator`, with `sandbox` a running
    `tangle_sandbox` sandbox instance.
    """
    if code_extraction_strategy != "llm" and (model or client):
        raise ValueError(
            "model and client may only be passed if code_extraction_strategy is 'llm'"
        )

    def _scorer(outputs: str, **kwargs: Any):
        cwd = sandbox_project_directory or DEFAULT_PROJECT_DIRECTORY
        sandbox.exec(f"mkdir -p '{cwd}'")
        sandbox.write(f"{cwd}/outputs.py", outputs)
        result = sandbox.exec(E2B_COMMAND, _exec_options(cwd, None))
        return _parse(result.stdout, result.stderr)

    return _create_base_code_evaluator(
        scorer=_scorer,
        code_extraction_strategy=code_extraction_strategy,
        code_extractor=code_extractor,
        model=model,
        client=client,
        run_name="tangle_pyright_evaluator",
        feedback_key="pyright_succeeded",
    )


def create_async_tangle_pyright_evaluator(
    *,
    sandbox: Any,
    sandbox_project_directory: Optional[str] = None,
    code_extraction_strategy: Literal["none", "llm", "markdown_code_blocks"] = "none",
    code_extractor: Optional[Callable[[Any], str]] = None,
    model: Optional[str] = None,
    client: Optional[BaseChatModel] = None,
) -> SimpleAsyncEvaluator:
    """Async version of `create_tangle_pyright_evaluator`, with `sandbox` an
    `AsyncSandbox` instance."""
    if code_extraction_strategy != "llm" and (model or client):
        raise ValueError(
            "model and client may only be passed if code_extraction_strategy is 'llm'"
        )

    async def _scorer(outputs: str, **kwargs: Any):
        cwd = sandbox_project_directory or DEFAULT_PROJECT_DIRECTORY
        await sandbox.exec(f"mkdir -p '{cwd}'")
        await sandbox.write(f"{cwd}/outputs.py", outputs)
        result = await sandbox.exec(E2B_COMMAND, _exec_options(cwd, None))
        return _parse(result.stdout, result.stderr)

    return _create_async_base_code_evaluator(
        scorer=_scorer,
        code_extraction_strategy=code_extraction_strategy,
        code_extractor=code_extractor,
        model=model,
        client=client,
        run_name="tangle_pyright_evaluator",
        feedback_key="pyright_succeeded",
    )
