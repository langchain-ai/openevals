from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableLambda

from openevals.llm import create_async_llm_as_judge
from openevals.trajectory.llm import create_async_trajectory_llm_as_judge


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("factory", "outputs"),
    [
        (create_async_llm_as_judge, "candidate"),
        (
            create_async_trajectory_llm_as_judge,
            [{"role": "assistant", "content": "candidate"}],
        ),
    ],
)
async def test_async_judge_awaits_async_only_runnable_prompt(factory, outputs):
    async def render(params):
        return ChatPromptValue(
            messages=[HumanMessage(content=f"Grade {params['outputs']}")]
        )

    judge = MagicMock(spec=BaseChatModel)
    invoke = AsyncMock(return_value={"score": True})
    judge.with_structured_output.return_value.ainvoke = invoke
    evaluator = factory(prompt=RunnableLambda(render), judge=judge, use_reasoning=False)

    result = await evaluator(outputs=outputs)

    assert result["score"] is True
    invoke.assert_awaited_once()
    message = invoke.await_args.args[0][0]
    assert message["role"] == "user"
    assert message["content"].startswith("Grade ")
    assert "candidate" in message["content"]
