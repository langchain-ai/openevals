from typing import Any

from openevals.trajectory.strict import _scorer as _strict_scorer
from openevals.types import (
    ChatCompletionMessage,
    ToolArgsMatchMode,
    ToolArgsMatchOverrides,
)


def _scorer(
    *,
    outputs: list[ChatCompletionMessage],
    reference_outputs: list[ChatCompletionMessage],
    tool_args_match_mode: ToolArgsMatchMode,
    tool_args_match_overrides: ToolArgsMatchOverrides | None = None,
    **kwargs: Any,
) -> bool:
    reference_turns = [
        message
        for message in reference_outputs
        if message["role"] == "assistant" and message.get("tool_calls")
    ]
    if not reference_turns:
        raise ValueError(
            "Ordered superset trajectory match requires a reference with tool calls"
        )

    next_reference = 0
    for message in outputs:
        if message["role"] != "assistant" or not message.get("tool_calls"):
            continue
        if _strict_scorer(
            outputs=[message],
            reference_outputs=[reference_turns[next_reference]],
            tool_args_match_mode=tool_args_match_mode,
            tool_args_match_overrides=tool_args_match_overrides,
        ):
            next_reference += 1
            if next_reference == len(reference_turns):
                return True
    return False
