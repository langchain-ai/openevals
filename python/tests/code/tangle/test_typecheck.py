import os

import pytest
from tangle_sandbox import Sandbox, SandboxStatus

from openevals.code.tangle.pyright import create_tangle_pyright_evaluator


@pytest.fixture(scope="module")
def sandbox():
    client = Sandbox(
        api_key=os.environ["TANGLE_API_KEY"],
        base_url="https://sandbox.tangle.tools",
        timeout_ms=600_000,
    )
    sandbox = client.create()
    sandbox.wait_for(SandboxStatus.RUNNING)
    yield sandbox
    sandbox.delete()


@pytest.mark.skipif(
    os.environ.get("TANGLE_API_KEY") is None,
    reason="TANGLE_API_KEY is not set",
)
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
        pytest.param(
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
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "Pyright 1.1.411 flags graph.invoke({}) with reportArgumentType under langgraph 1.2.24 and 1.3.3, with or without a sandbox; the upstream E2B copy of this case never runs in CI (no E2B_API_KEY). Strict, so it turns red once the fixture or Pyright changes."
                ),
            ),
        ),
    ],
)
def test_tangle_pyright_evaluator(inputs, outputs, expected_result, sandbox):
    evaluator = create_tangle_pyright_evaluator(
        sandbox=sandbox,
    )
    eval_result = evaluator(inputs=inputs, outputs=outputs)
    assert eval_result["score"] == expected_result
