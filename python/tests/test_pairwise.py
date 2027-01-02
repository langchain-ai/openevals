import json
from types import SimpleNamespace

import pytest
from openevals import create_async_pairwise_llm_as_judge, create_pairwise_llm_as_judge

INPUT = "The signed order calls for monthly billing starting at go-live."
CANDIDATE = "Monthly billing starts at go-live."
BASELINE = "Annual billing starts on signature."
RUBRIC = "Prefer the answer that matches the signed billing terms."
EXPECTED = {
    ("A", "B"): 1,
    ("B", "A"): 0,
    ("tie", "tie"): 0.5,
}


@pytest.mark.parametrize("first", ["A", "B", "tie"])
@pytest.mark.parametrize("second", ["A", "B", "tie"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_pairwise_reports_preference_only_on_agreement(first, second, is_async):
    calls = []
    winners = iter([first, second])

    def create(**kwargs):
        calls.append(kwargs)
        judgment = {"winner": next(winners), "reasoning": "Checked signed terms."}
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=json.dumps(judgment)))
            ]
        )

    async def acreate(**kwargs):
        return create(**kwargs)

    judge = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=acreate if is_async else create)
        )
    )
    args = {"inputs": INPUT, "outputs": CANDIDATE, "reference_outputs": BASELINE}
    if is_async:
        evaluator = create_async_pairwise_llm_as_judge(
            model="fixture", judge=judge, rubric=RUBRIC
        )
        feedback = await evaluator(**args)
    else:
        evaluator = create_pairwise_llm_as_judge(
            model="fixture", judge=judge, rubric=RUBRIC
        )
        feedback = evaluator(**args)

    assert len(calls) == 2
    prompts = [call["messages"][0]["content"] for call in calls]
    assert all(INPUT in prompt and RUBRIC in prompt for prompt in prompts)
    assert prompts[0].endswith(f"Answer A:\n{CANDIDATE}\n\nAnswer B:\n{BASELINE}")
    assert prompts[1].endswith(f"Answer A:\n{BASELINE}\n\nAnswer B:\n{CANDIDATE}")
    expected = EXPECTED.get((first, second))
    scores = {item["key"]: item["score"] for item in feedback}
    assert scores.pop("pairwise_order_agreement") is (expected is not None)
    assert scores == ({} if expected is None else {"pairwise_preference": expected})


def test_pairwise_rejects_an_unknown_judgment():
    def create(**_kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"winner":"C","reasoning":""}')
                )
            ]
        )

    judge = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    evaluator = create_pairwise_llm_as_judge(model="fixture", judge=judge)
    with pytest.raises(ValueError, match="winner A, B, or tie"):
        evaluator(inputs=INPUT, outputs=CANDIDATE, reference_outputs=BASELINE)
