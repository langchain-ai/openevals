import json

from openevals.trajectory.llm import _format_inputs


RESULTS = {"a": "18", "b": "23"}


def _trajectory(call_ids, result_ids):
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": json.dumps({"city": city}),
                    },
                }
                for call_id, city in zip(call_ids, ["Paris", "Tokyo"])
            ],
        },
        *[
            {"role": "tool", "tool_call_id": result_id, "content": RESULTS[result_id]}
            for result_id in result_ids
        ],
    ]


def test_parallel_tool_call_ids_keep_calls_and_results_linked():
    formatted_ab = _format_inputs(_trajectory(["a", "b"], ["b", "a"]), None)[0]
    formatted_ba = _format_inputs(_trajectory(["b", "a"], ["b", "a"]), None)[0]

    # Same arguments and results, different call ids: the judge must be able to
    # tell which result belongs to which call.
    assert formatted_ab != formatted_ba
    assert "<tool_call>\n<id>a</id>\n<name>weather</name>" in formatted_ab
    assert "<tool_call>\n<id>b</id>\n<name>weather</name>" in formatted_ab
    assert "<tool_result>\n<id>a</id>\n<content>18</content>" in formatted_ab


def test_tool_calls_without_ids_keep_previous_format():
    outputs = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "weather",
                        "arguments": json.dumps({"city": "Paris"}),
                    }
                }
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "18"},
    ]

    formatted = _format_inputs(outputs, None)[0]

    assert (
        "<tool_call>\n<name>weather</name>\n"
        '<arguments>{"city": "Paris"}</arguments>\n</tool_call>'
    ) in formatted
    assert (
        "<tool_result>\n<id>a</id>\n<content>18</content>\n</tool_result>" in formatted
    )
