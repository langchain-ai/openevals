import json

import pytest

from openevals.trajectory.match import (
    create_async_trajectory_match_evaluator,
    create_trajectory_match_evaluator,
)


def _tool_call(args: dict, name: str = "search") -> dict:
    return {"function": {"name": name, "arguments": json.dumps(args)}}


def _trajectory(*tool_calls: dict) -> list[dict]:
    return [
        {"role": "user", "content": "Find the flights."},
        {"role": "assistant", "content": "", "tool_calls": list(tool_calls)},
    ]


NARROW = _tool_call({"origin": "SFO"})
BROAD = _tool_call({"origin": "SFO", "destination": "JFK"})


@pytest.mark.parametrize(
    "trajectory_match_mode", ["strict", "unordered", "subset", "superset"]
)
@pytest.mark.parametrize(
    "tool_args_match_mode, outputs, reference_outputs",
    [
        ("superset", _trajectory(BROAD, NARROW), _trajectory(NARROW, BROAD)),
        ("subset", _trajectory(NARROW, BROAD), _trajectory(BROAD, NARROW)),
    ],
)
def test_order_of_tool_calls_does_not_decide_the_match(
    trajectory_match_mode, tool_args_match_mode, outputs, reference_outputs
):
    evaluator = create_trajectory_match_evaluator(
        trajectory_match_mode=trajectory_match_mode,
        tool_args_match_mode=tool_args_match_mode,
    )
    result = evaluator(outputs=outputs, reference_outputs=reference_outputs)
    assert result["score"] is True


@pytest.mark.parametrize(
    "trajectory_match_mode", ["strict", "unordered", "subset", "superset"]
)
@pytest.mark.asyncio
async def test_order_of_tool_calls_does_not_decide_the_match_async(
    trajectory_match_mode,
):
    evaluator = create_async_trajectory_match_evaluator(
        trajectory_match_mode=trajectory_match_mode,
        tool_args_match_mode="superset",
    )
    result = await evaluator(
        outputs=_trajectory(BROAD, NARROW),
        reference_outputs=_trajectory(NARROW, BROAD),
    )
    assert result["score"] is True


@pytest.mark.parametrize("trajectory_match_mode", ["strict", "unordered", "superset"])
def test_one_output_call_cannot_satisfy_two_reference_calls(trajectory_match_mode):
    evaluator = create_trajectory_match_evaluator(
        trajectory_match_mode=trajectory_match_mode,
        tool_args_match_mode="superset",
    )
    result = evaluator(
        outputs=_trajectory(BROAD, _tool_call({"origin": "LAX"})),
        reference_outputs=_trajectory(NARROW, NARROW),
    )
    assert result["score"] is False


def test_matcher_override_uses_the_assignment():
    evaluator = create_trajectory_match_evaluator(
        trajectory_match_mode="unordered",
        tool_args_match_overrides={
            "search": lambda output, reference: reference.items() <= output.items()
        },
    )
    result = evaluator(
        outputs=_trajectory(BROAD, NARROW),
        reference_outputs=_trajectory(NARROW, BROAD),
    )
    assert result["score"] is True


def _counting_matcher(match):
    calls = []

    def matcher(output, reference):
        calls.append((output, reference))
        return match(output, reference)

    return matcher, calls


@pytest.mark.parametrize("count", [32, 256])
def test_repeated_calls_compare_each_reference_call_once(count):
    matcher, calls = _counting_matcher(lambda output, reference: output == reference)
    trajectory = _trajectory(*[_tool_call({"origin": "SFO"}) for _ in range(count)])
    evaluator = create_trajectory_match_evaluator(
        trajectory_match_mode="superset",
        tool_args_match_overrides={"search": matcher},
    )
    result = evaluator(outputs=trajectory, reference_outputs=trajectory)
    assert result["score"] is True
    assert len(calls) == count


def test_moving_an_assignment_compares_each_pair_at_most_once():
    matcher, calls = _counting_matcher(
        lambda output, reference: reference.items() <= output.items()
    )
    evaluator = create_trajectory_match_evaluator(
        trajectory_match_mode="superset",
        tool_args_match_overrides={"search": matcher},
    )
    result = evaluator(
        outputs=_trajectory(BROAD, NARROW),
        reference_outputs=_trajectory(NARROW, BROAD),
    )
    assert result["score"] is True
    assert len(calls) <= 4
    assert len(calls) == len({json.dumps(call, sort_keys=True) for call in calls})


def test_unmatched_reference_call_stops_the_search():
    matcher, calls = _counting_matcher(lambda output, reference: output == reference)
    evaluator = create_trajectory_match_evaluator(
        trajectory_match_mode="superset",
        tool_args_match_overrides={"search": matcher},
    )
    result = evaluator(
        outputs=_trajectory(*[_tool_call({"origin": "SFO"}) for _ in range(16)]),
        reference_outputs=_trajectory(
            _tool_call({"origin": "LAX"}),
            *[_tool_call({"origin": "SFO"}) for _ in range(15)],
        ),
    )
    assert result["score"] is False
    # Only the unmatched reference call is compared, once per output call
    assert len(calls) == 16
