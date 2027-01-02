import inspect

import pytest

from openevals.json import (
    create_async_json_match_evaluator,
    create_json_match_evaluator,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "factory", [create_json_match_evaluator, create_async_json_match_evaluator]
)
@pytest.mark.parametrize("inputs", [None, {"query": "request context"}])
@pytest.mark.parametrize(
    "aggregator, expected",
    [
        (None, {"json_match:inputs": 1, "json_match:value": 0}),
        ("average", {"json_match:average": 0.5}),
        ("all", {"json_match:all": 0}),
    ],
)
async def test_json_match_accepts_evaluator_inputs(
    factory, inputs, aggregator, expected
):
    # A shared evaluator runner can pass context alongside the model output,
    # which may itself contain a field named "inputs".
    params = {
        "inputs": inputs,
        "outputs": {"inputs": "token", "value": 7},
        "reference_outputs": {"inputs": "token", "value": 8},
    }
    results = factory(aggregator=aggregator)(**params)
    if inspect.isawaitable(results):
        results = await results
    assert {item["key"]: item["score"] for item in results} == expected
