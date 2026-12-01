__all__ = [
    "_is_trajectory_superset",
    "_extract_tool_calls",
    "_get_matcher_for_tool_name",
    "_normalize_to_openai_messages_list",
    "_convert_to_openai_message",
]

import json
from collections import deque

from openevals.types import (
    ChatCompletionMessage,
    ToolArgsMatchMode,
    ToolArgsMatchOverrides,
)
from langchain_core.messages import BaseMessage
from langchain_core.messages.utils import convert_to_openai_messages
from typing import Callable, Optional, Union


# More flexible version of converting to OpenAI messages for trajectories
def _convert_to_openai_message(
    message: Union[ChatCompletionMessage, BaseMessage, dict],
) -> ChatCompletionMessage:
    if not isinstance(message, BaseMessage):
        message = dict(message)
        if message.get("role") in ["ai", "assistant"] and message.get("tool_calls"):
            message["tool_calls"] = [
                {**tool_call, "id": tool_call.get("id", "")}
                for tool_call in message["tool_calls"]
            ]
        if message.get("role") == "tool" and message.get("tool_call_id") is None:
            message["tool_call_id"] = ""
        if message.get("content") is None:
            message["content"] = ""
    converted = convert_to_openai_messages([message])[0]  # type: ignore
    if isinstance(message, BaseMessage):
        if message.id is not None and converted.get("id") is None:
            converted["id"] = message.id
    else:
        if message.get("id") is not None and converted.get("id") is None:
            converted["id"] = message.get("id")
    return converted  # type: ignore


def _normalize_to_openai_messages_list(
    messages: Optional[
        Union[
            list[ChatCompletionMessage], list[BaseMessage], ChatCompletionMessage, dict
        ]
    ],
) -> list[ChatCompletionMessage]:
    if messages is None:
        return []
    if isinstance(messages, dict):
        if "role" in messages:
            messages = [messages]  # type: ignore
        elif "messages" in messages:
            messages = messages["messages"]  # type: ignore
        else:
            raise ValueError("if messages is a dict, it must contain a 'messages' key")
    if not isinstance(messages, list):
        messages = [messages]  # type: ignore
    return [_convert_to_openai_message(message) for message in messages]  # type: ignore


def _normalize_tool_call(tool_call: dict) -> dict:
    if "function" in tool_call:
        return {
            "name": tool_call["function"]["name"],
            "args": json.loads(tool_call["function"]["arguments"]),
        }
    else:
        return tool_call


def _extract_tool_calls(messages: list[ChatCompletionMessage]) -> list[dict]:
    tool_calls: list[dict] = []
    for message in messages:
        if "tool_calls" in message:
            normalized_tool_calls = [
                _normalize_tool_call(tool_call)
                for tool_call in message["tool_calls"] or []
            ]
            tool_calls.extend(normalized_tool_calls)
    return tool_calls


def _can_assign_all(
    ref_count: int, out_count: int, matches: Callable[[int, int], bool]
) -> bool:
    # Each reference tool call needs its own output tool call. With a partial
    # args match, the first output call taken may be the only one that fits a
    # later reference call, so move earlier assignments when that frees a match.
    # A free output call is tried first, so the usual case compares each
    # reference call with one output call. Each pair is compared at most once.
    if ref_count > out_count:
        return False
    cache: dict[tuple[int, int], bool] = {}

    def cached_matches(ref_idx: int, out_idx: int) -> bool:
        key = (ref_idx, out_idx)
        if key not in cache:
            cache[key] = matches(ref_idx, out_idx)
        return cache[key]

    free = dict.fromkeys(range(out_count))
    assigned: dict[int, int] = {}
    for start in range(ref_count):
        queue = deque([start])
        # For each reference call reached, the assignment it was reached through
        parent: dict[int, Optional[tuple[int, int]]] = {start: None}
        while queue:
            ref_idx = queue.popleft()
            out_idx = next((i for i in free if cached_matches(ref_idx, i)), None)
            if out_idx is not None:
                # Shift each assignment along the path back to the start
                del free[out_idx]
                while True:
                    assigned[out_idx] = ref_idx
                    step = parent[ref_idx]
                    if step is None:
                        break
                    ref_idx, out_idx = step
                break
            for out_idx, owner in assigned.items():
                if owner not in parent and cached_matches(ref_idx, out_idx):
                    parent[owner] = (ref_idx, out_idx)
                    queue.append(owner)
        else:
            return False
    return True


def _is_trajectory_superset(
    outputs: list[ChatCompletionMessage],
    reference_outputs: list[ChatCompletionMessage],
    tool_args_match_mode: ToolArgsMatchMode,
    tool_args_match_overrides: Optional[ToolArgsMatchOverrides] = None,
    swapped: bool = False,
):
    # Set `swapped` when the caller passes the reference trajectory as `outputs`
    # and the model trajectory as `reference_outputs`, so tool args matchers
    # still receive the model's args first and the reference's args second.
    output_tool_calls = _extract_tool_calls(outputs)
    reference_tool_calls = _extract_tool_calls(reference_outputs)

    def matches(ref_idx: int, out_idx: int) -> bool:
        ref_call = reference_tool_calls[ref_idx]
        out_call = output_tool_calls[out_idx]
        # Names must match
        if ref_call["name"] != out_call["name"]:
            return False
        # Check tool args according to match mode
        matcher = _get_matcher_for_tool_name(
            ref_call["name"], tool_args_match_mode, tool_args_match_overrides
        )
        if swapped:
            return matcher(ref_call["args"], out_call["args"])
        return matcher(out_call["args"], ref_call["args"])

    return _can_assign_all(len(reference_tool_calls), len(output_tool_calls), matches)


def _exact_match(tool_call: dict, reference_tool_call: dict) -> bool:
    return tool_call == reference_tool_call


def _subset_match(tool_call: dict, reference_tool_call: dict) -> bool:
    # Every key-value pair in tool_call must exist in reference_tool_call
    return all(
        key in reference_tool_call and reference_tool_call[key] == value
        for key, value in tool_call.items()
    )


def _superset_match(tool_call: dict, reference_tool_call: dict) -> bool:
    # Every key-value pair in reference_tool_call must exist in tool_call
    return all(
        key in tool_call and tool_call[key] == value
        for key, value in reference_tool_call.items()
    )


def _ignore_match(tool_call: dict, reference_tool_call: dict) -> bool:
    return True


def _get_matcher_for_comparison_mode(
    mode: ToolArgsMatchMode,
) -> Callable[[dict, dict], bool]:
    if mode == "exact":
        return _exact_match
    elif mode == "subset":
        return _subset_match
    elif mode == "superset":
        return _superset_match
    else:
        return _ignore_match


def _get_partial_matcher_on_keys(keys: list[str]) -> Callable[[dict, dict], bool]:
    missing = object()

    def get_nested_value(d: dict, key_path: str):
        current = d
        for part in key_path.split("."):
            if not isinstance(current, dict) or part not in current:
                return missing
            current = current[part]  # type: ignore
        return current

    def matcher(output_call: dict, reference_call: dict) -> bool:
        for key in keys:
            output_value = get_nested_value(output_call, key)
            reference_value = get_nested_value(reference_call, key)
            if (
                output_value is missing
                or reference_value is missing
                or output_value != reference_value
            ):
                return False
        return True

    return matcher


def _get_matcher_for_tool_name(
    tool_call_name: str,
    tool_args_match_mode: ToolArgsMatchMode,
    tool_args_match_overrides: Optional[ToolArgsMatchOverrides],
) -> Callable[[dict, dict], bool]:
    matcher = _get_matcher_for_comparison_mode(tool_args_match_mode)
    if tool_args_match_overrides is not None and tool_args_match_overrides.get(
        tool_call_name, False
    ):
        override = tool_args_match_overrides.get(tool_call_name)
        if isinstance(override, str):
            matcher = _get_matcher_for_comparison_mode(override)
        elif callable(override):
            matcher = override
        elif isinstance(override, list):
            matcher = _get_partial_matcher_on_keys(override)
        else:
            raise ValueError(f"Invalid tool args match override: {override}")
    return matcher
