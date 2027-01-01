import os

import pytest
from tangle_sandbox import AsyncSandbox, SandboxStatus

from openevals.code.tangle.execution import create_async_tangle_execution_evaluator


@pytest.mark.skipif(
    os.environ.get("TANGLE_API_KEY") is None,
    reason="TANGLE_API_KEY is not set",
)
@pytest.mark.asyncio
@pytest.mark.langsmith(output_keys=["outputs"])
@pytest.mark.parametrize(
    "inputs, outputs, expected_result",
    [
        (
            "Generate an app with a bad import.",
            """
from tyjfieowjiofewjiooiing import foo

foo()
""",
            False,
        ),
        (
            "Generate a bad LangGraph app.",
            """
from typing import Annotated

from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


class State(TypedDict):
    messages: Annotated[list, add_messages]

builder = StateGraph(State)
builder.add_node("start", lambda state: state)
builder.compile()

builder.invoke({})
""",
            False,
        ),
        (
            "Generate a good LangGraph app.",
            """
import json
from typing import Annotated

from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


class State(TypedDict):
    messages: Annotated[list, add_messages]

builder = StateGraph(State)
builder.add_node("start", lambda state: state)
builder.add_edge(START, "start")
graph = builder.compile()

graph.invoke({})
""",
            True,
        ),
    ],
)
async def test_async_tangle_execution_evaluator(inputs, outputs, expected_result):
    client = AsyncSandbox(
        api_key=os.environ["TANGLE_API_KEY"],
        base_url="https://sandbox.tangle.tools",
        timeout_ms=600_000,
    )
    sandbox = await client.create()
    await sandbox.wait_for(SandboxStatus.RUNNING)
    evaluator = create_async_tangle_execution_evaluator(
        sandbox=sandbox,
    )
    eval_result = await evaluator(inputs=inputs, outputs=outputs)
    await sandbox.delete()
    assert eval_result["score"] == expected_result
