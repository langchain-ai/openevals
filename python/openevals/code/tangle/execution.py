from typing import Any, Callable, Literal, Optional

from langchain_core.language_models.chat_models import BaseChatModel

from openevals.code.base import (
    _create_async_base_code_evaluator,
    _create_base_code_evaluator,
)
from openevals.code.e2b.sandbox.files import _create_e2b_execution_command
from openevals.types import SimpleAsyncEvaluator, SimpleEvaluator

# Tangle sandboxes run commands as the `agent` user, whose home is writable.
DEFAULT_PROJECT_DIRECTORY = "/home/agent/openevals"
COMMAND_TIMEOUT_MS = 600_000


def _exec_options(cwd: str, environment_variables: Optional[dict[str, str]]):
    from tangle_sandbox import ExecOptions

    return ExecOptions(
        cwd=cwd, env=environment_variables, timeout_ms=COMMAND_TIMEOUT_MS
    )


def create_tangle_execution_evaluator(
    *,
    sandbox: Any,
    environment_variables: Optional[dict[str, str]] = None,
    execution_command: str = "python",
    sandbox_project_directory: Optional[str] = None,
    code_extraction_strategy: Literal["none", "llm", "markdown_code_blocks"] = "none",
    code_extractor: Optional[Callable[[Any], str]] = None,
    model: Optional[str] = None,
    client: Optional[BaseChatModel] = None,
) -> SimpleEvaluator:
    """Creates an evaluator that executes code in a Tangle sandbox and returns whether
    execution was successful. Takes the same arguments as `create_e2b_execution_evaluator`,
    with `sandbox` a running `tangle_sandbox` sandbox instance.
    """
    if code_extraction_strategy != "llm" and (model or client):
        raise ValueError(
            "model and client may only be passed if code_extraction_strategy is 'llm'"
        )

    def _scorer(outputs: str, **kwargs: Any):
        cwd = sandbox_project_directory or DEFAULT_PROJECT_DIRECTORY
        sandbox.exec(f"mkdir -p '{cwd}'")
        sandbox.write(f"{cwd}/outputs.py", outputs)
        cmd = _create_e2b_execution_command(execution_command=execution_command)
        result = sandbox.exec(cmd, _exec_options(cwd, environment_variables))
        if result.exit_code == 0:
            return True, None
        return False, f"{result.stdout}{result.stderr}"

    return _create_base_code_evaluator(
        scorer=_scorer,
        code_extraction_strategy=code_extraction_strategy,
        code_extractor=code_extractor,
        model=model,
        client=client,
        run_name="tangle_execution_evaluator",
        feedback_key="execution_succeeded",
    )


def create_async_tangle_execution_evaluator(
    *,
    sandbox: Any,
    environment_variables: Optional[dict[str, str]] = None,
    execution_command: str = "python",
    sandbox_project_directory: Optional[str] = None,
    code_extraction_strategy: Literal["none", "llm", "markdown_code_blocks"] = "none",
    code_extractor: Optional[Callable[[Any], str]] = None,
    model: Optional[str] = None,
    client: Optional[BaseChatModel] = None,
) -> SimpleAsyncEvaluator:
    """Async version of `create_tangle_execution_evaluator`, with `sandbox` an
    `AsyncSandbox` instance."""
    if code_extraction_strategy != "llm" and (model or client):
        raise ValueError(
            "model and client may only be passed if code_extraction_strategy is 'llm'"
        )

    async def _scorer(outputs: str, **kwargs: Any):
        cwd = sandbox_project_directory or DEFAULT_PROJECT_DIRECTORY
        await sandbox.exec(f"mkdir -p '{cwd}'")
        await sandbox.write(f"{cwd}/outputs.py", outputs)
        cmd = _create_e2b_execution_command(execution_command=execution_command)
        result = await sandbox.exec(cmd, _exec_options(cwd, environment_variables))
        if result.exit_code == 0:
            return True, None
        return False, f"{result.stdout}{result.stderr}"

    return _create_async_base_code_evaluator(
        scorer=_scorer,
        code_extraction_strategy=code_extraction_strategy,
        code_extractor=code_extractor,
        model=model,
        client=client,
        run_name="tangle_execution_evaluator",
        feedback_key="execution_succeeded",
    )
