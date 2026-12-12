import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from openevals.llm import create_async_llm_as_judge, create_llm_as_judge


class StubJudge(BaseChatModel):
    captured: list = []

    @property
    def _llm_type(self) -> str:
        return "stub"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError

    def with_structured_output(self, schema, **kwargs):
        def _record(prompt_value):
            self.captured.append(str(prompt_value))
            return {"score": True, "reasoning": "ok"}

        return RunnableLambda(_record)


def _params():
    human = HumanMessage(content="hi")
    out = AIMessage(content="hello")
    ref = AIMessage(content="hello")
    params = {
        "inputs": {"messages": [human], "meta": "keep"},
        "outputs": {"messages": [out]},
        "reference_outputs": {"messages": [ref]},
    }
    return params, (human, out, ref)


def _assert_unchanged(params, originals, captured):
    human, out, ref = originals
    assert params["inputs"]["messages"][0] is human
    assert params["outputs"]["messages"][0] is out
    assert params["reference_outputs"]["messages"][0] is ref
    assert isinstance(params["inputs"]["messages"][0], HumanMessage)
    assert isinstance(params["outputs"]["messages"][0], AIMessage)
    assert isinstance(params["reference_outputs"]["messages"][0], AIMessage)
    assert '"role": "user"' in captured[0]
    assert '"role": "assistant"' in captured[0]
    assert '"meta": "keep"' in captured[0]


def test_llm_as_judge_does_not_mutate_message_dicts():
    params, originals = _params()
    stub = StubJudge(captured=[])
    judge = create_llm_as_judge(
        prompt="{inputs} {outputs} {reference_outputs}", judge=stub
    )
    assert judge(**params)["score"] is True
    _assert_unchanged(params, originals, stub.captured)


@pytest.mark.asyncio
async def test_async_llm_as_judge_does_not_mutate_message_dicts():
    params, originals = _params()
    stub = StubJudge(captured=[])
    judge = create_async_llm_as_judge(
        prompt="{inputs} {outputs} {reference_outputs}", judge=stub
    )
    assert (await judge(**params))["score"] is True
    _assert_unchanged(params, originals, stub.captured)
