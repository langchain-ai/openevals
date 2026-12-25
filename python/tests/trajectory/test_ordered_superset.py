import json

import pytest

from openevals import create_trajectory_match_evaluator
from openevals.trajectory.match import create_async_trajectory_match_evaluator


def _turn(*names: str, quote_id: str = "Q-42") -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "id": name,
                "function": {
                    "name": name,
                    "arguments": json.dumps({"quote_id": quote_id}),
                },
            }
            for name in names
        ],
    }


approval = _turn("check_quote_approval")
send = _turn("send_quote")
lookup = _turn("lookup_account")


@pytest.mark.parametrize(
    ("outputs", "reference", "expected"),
    [
        ([approval, lookup, send], [approval, send], True),
        ([send, lookup, approval], [approval, send], False),
        ([_turn("check_quote_approval", "send_quote")], [approval, send], False),
        (
            [_turn("check_quote_approval", quote_id="Q-99"), send],
            [approval, send],
            False,
        ),
        ([approval], [approval, approval], False),
        ([], [approval], False),
        (
            [_turn("lookup_account", "check_quote_approval"), send],
            [_turn("check_quote_approval", "lookup_account"), send],
            True,
        ),
    ],
)
def test_ordered_superset(outputs, reference, expected):
    evaluator = create_trajectory_match_evaluator(
        trajectory_match_mode="ordered_superset"
    )
    result = evaluator(outputs=outputs, reference_outputs=reference)
    assert result["key"] == "trajectory_ordered_superset_match"
    assert result["score"] is expected


def test_ordered_superset_rejects_a_reference_without_tool_calls():
    evaluator = create_trajectory_match_evaluator(
        trajectory_match_mode="ordered_superset"
    )
    with pytest.raises(ValueError, match="requires a reference with tool calls"):
        evaluator(
            outputs=[approval],
            reference_outputs=[{"role": "assistant", "content": "Approved"}],
        )


@pytest.mark.asyncio
async def test_async_ordered_superset_tool_arg_override():
    evaluator = create_async_trajectory_match_evaluator(
        trajectory_match_mode="ordered_superset",
        tool_args_match_overrides={"check_quote_approval": "ignore"},
    )
    result = await evaluator(
        outputs=[_turn("check_quote_approval", quote_id="Q-99"), lookup, send],
        reference_outputs=[approval, send],
    )
    assert result["score"] is True
