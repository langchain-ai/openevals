import json

import pytest
from openevals.trajectory.match import (
    create_async_trajectory_match_evaluator,
    create_trajectory_match_evaluator,
)


def _trajectory(args: dict) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "approve",
                        "arguments": json.dumps(args),
                    },
                }
            ],
        }
    ]


@pytest.mark.parametrize(
    "trajectory_match_mode", ["strict", "unordered", "subset", "superset"]
)
@pytest.mark.parametrize("tool_args_match_mode", ["exact", "subset", "superset"])
@pytest.mark.parametrize(
    "output_value, reference_value, expected",
    [
        (1, True, False),
        (False, 0, False),
        ({"items": [0]}, {"items": [False]}, False),
        (True, True, True),
        (1, 1.0, True),
    ],
)
def test_tool_arg_json_types(
    trajectory_match_mode, tool_args_match_mode, output_value, reference_value, expected
):
    evaluator = create_trajectory_match_evaluator(
        trajectory_match_mode=trajectory_match_mode,
        tool_args_match_mode=tool_args_match_mode,
    )
    result = evaluator(
        outputs=_trajectory({"value": output_value}),
        reference_outputs=_trajectory({"value": reference_value}),
    )

    assert result["score"] is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("trajectory_match_mode", ["strict", "unordered"])
@pytest.mark.parametrize("tool_args_match_mode", ["exact", "subset", "superset"])
async def test_async_tool_arg_json_types(trajectory_match_mode, tool_args_match_mode):
    evaluator = create_async_trajectory_match_evaluator(
        trajectory_match_mode=trajectory_match_mode,
        tool_args_match_mode=tool_args_match_mode,
    )
    result = await evaluator(
        outputs=_trajectory({"value": 1}),
        reference_outputs=_trajectory({"value": True}),
    )

    assert result["score"] is False


@pytest.mark.parametrize("trajectory_match_mode", ["strict", "unordered"])
def test_selected_nested_tool_arg_json_types(trajectory_match_mode):
    evaluator = create_trajectory_match_evaluator(
        trajectory_match_mode=trajectory_match_mode,
        tool_args_match_overrides={"approve": ["payload.value"]},
    )
    result = evaluator(
        outputs=_trajectory({"payload": {"value": [1]}, "other": "output"}),
        reference_outputs=_trajectory(
            {"payload": {"value": [True]}, "other": "reference"}
        ),
    )

    assert result["score"] is False
