import pytest

from openevals.json import (
    create_async_json_match_evaluator,
    create_json_match_evaluator,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("list_aggregator", ["all", "average"])
@pytest.mark.parametrize("use_rubric", [False, True])
async def test_optional_key_absent_on_both_sides(
    monkeypatch, list_aggregator, use_rubric
):
    # The third item has no "city" to evaluate on either side.
    records = [{"city": "Paris"}, {"city": "Lyon"}, {"country": "France"}]
    options = {"list_aggregator": list_aggregator}
    if use_rubric:
        options.update(model="test", rubric={"city": "Same city"}, use_reasoning=False)

        def judge(**kwargs):
            return {"city_0": True, "city_1": True}

        async def async_judge(**kwargs):
            return judge()

        monkeypatch.setattr(
            "openevals.json.match._create_llm_as_judge_scorer", lambda **kwargs: judge
        )
        monkeypatch.setattr(
            "openevals.json.match._create_async_llm_as_judge_scorer",
            lambda **kwargs: async_judge,
        )

    evaluate = create_json_match_evaluator(**options)
    evaluate_async = create_async_json_match_evaluator(**options)
    results = evaluate(outputs=records, reference_outputs=records)
    async_results = await evaluate_async(outputs=records, reference_outputs=records)
    for scores in (results, async_results):
        assert {r["key"]: r["score"] for r in scores} == {
            "json_match:city": 1,
            "json_match:country": 1,
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("list_aggregator", "expected"), [("all", 0), ("average", 0.5)]
)
async def test_optional_key_absent_on_one_side(list_aggregator, expected):
    outputs = [{"city": "Paris"}, {}, {"country": "France"}]
    reference = [{"city": "Paris"}, {"city": "Lyon"}, {"country": "France"}]
    options = {"list_match_mode": "ordered", "list_aggregator": list_aggregator}
    evaluate = create_json_match_evaluator(**options)
    evaluate_async = create_async_json_match_evaluator(**options)
    results = evaluate(outputs=outputs, reference_outputs=reference)
    async_results = await evaluate_async(outputs=outputs, reference_outputs=reference)
    for scores in (results, async_results):
        assert {r["key"]: r["score"] for r in scores} == {
            "json_match:city": expected,
            "json_match:country": 1,
        }
