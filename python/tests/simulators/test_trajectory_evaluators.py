import pytest

from openevals.simulators import (
    run_multiturn_simulation,
    run_multiturn_simulation_async,
)


def _app(message, *, thread_id):
    return {"role": "assistant", "content": "The ticket is open."}


@pytest.mark.parametrize("reference", [None, "expected reply"])
def test_trajectory_evaluator_arguments(reference):
    def reply(*, outputs):
        return {
            "key": "reply",
            "score": outputs[-1]["content"] == "The ticket is open.",
        }

    def compare(*, outputs, reference_outputs):
        return {"key": "compare", "score": reference_outputs == reference}

    def flexible(**kwargs):
        return {"key": "flexible", "score": kwargs["reference_outputs"] == reference}

    result = run_multiturn_simulation(
        app=_app,
        user=["Ticket status?"],
        max_turns=1,
        reference_outputs=reference,
        trajectory_evaluators=[reply, compare, flexible],
    )
    assert result["evaluator_results"] == [
        {"key": "reply", "score": True},
        {"key": "compare", "score": True},
        {"key": "flexible", "score": True},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("reference", [None, "expected reply"])
async def test_async_trajectory_evaluator_arguments(reference):
    async def reply(*, outputs):
        return {
            "key": "reply",
            "score": outputs[-1]["content"] == "The ticket is open.",
        }

    async def compare(*, outputs, reference_outputs):
        return {"key": "compare", "score": reference_outputs == reference}

    result = await run_multiturn_simulation_async(
        app=_app,
        user=["Ticket status?"],
        max_turns=1,
        reference_outputs=reference,
        trajectory_evaluators=[reply, compare],
    )
    assert result["evaluator_results"] == [
        {"key": "reply", "score": True},
        {"key": "compare", "score": True},
    ]


def test_evaluator_type_error_is_not_retried(capsys):
    calls = []

    def broken(*, outputs, reference_outputs=None):
        calls.append(reference_outputs)
        raise TypeError("invalid grade")

    result = run_multiturn_simulation(
        app=_app,
        user=["Ticket status?"],
        max_turns=1,
        reference_outputs="expected reply",
        trajectory_evaluators=[broken],
    )
    assert calls == ["expected reply"]
    assert result["evaluator_results"] == []
    assert "invalid grade" in capsys.readouterr().out
