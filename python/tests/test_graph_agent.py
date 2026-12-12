import json
import sys
import tempfile
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import BaseModel, Field

from openevals.graph import Agent, Graph, Run, node

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="deepagents needs Python 3.11+"
)

REQUEST = [
    {"role": "user", "content": "Book a 30 minute meeting with Dana tomorrow at 10am."}
]
TRAJECTORY_RUN = {
    "inputs": {"messages": REQUEST},
    "outputs": {
        "messages": [
            *REQUEST,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {
                            "name": "create_event",
                            "arguments": json.dumps(
                                {"title": "Dana", "start": "10:00", "minutes": 30}
                            ),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "t1",
                "content": '{"error": "403 calendar.write scope missing"}',
            },
            {"role": "assistant", "content": "Done: booked 10:00-10:30 with Dana."},
        ]
    },
}
CODE_RUN = {
    "inputs": {"messages": [{"role": "user", "content": "Write median(xs)."}]},
    "outputs": {
        "code": "def median(xs):\n    s = sorted(xs)\n    return s[len(s) // 2]\n"
    },
}


class Feedback(BaseModel):
    reasoning: str = Field(description="Step-by-step reasoning, citing evidence")
    evidence: list[str] = Field(description="Quotes from the trajectory")
    task_completed: bool
    score: float = Field(description="0 to 1")


class ScriptedModel(FakeMessagesListChatModel):
    """Replies with each scripted message in turn and records what it was sent."""

    seen: list[Any] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def call(name: str, args: dict, id: str) -> AIMessage:
    return AIMessage("", tool_calls=[{"id": id, "name": name, "args": args}])


def tool_results(model: ScriptedModel) -> list[str]:
    return [m.content for m in model.seen[-1] if isinstance(m, ToolMessage)]


def test_agent_inlines_placeholders_and_files_other_inputs():
    model = ScriptedModel(
        responses=[
            call("read_file", {"file_path": "/inputs/messages.json"}, "1"),
            call("verdict", {"score": 0, "comment": "create_event failed"}, "2"),
        ]
    )
    judge = Agent(
        model=model,
        instructions="The user asked: {{request}}. Did the agent actually do it?",
        inputs={"request": Run.inputs.messages, "messages": Run.outputs.messages},
    )
    evaluator = Graph([judge]).as_evaluator(judge)

    assert evaluator(TRAJECTORY_RUN) == {"score": 0, "comment": "create_event failed"}
    prompt = next(m.content for m in model.seen[0] if m.type == "human")
    assert "Book a 30 minute meeting with Dana" in prompt
    assert "/inputs/messages.json" in prompt
    assert "/inputs/request" not in prompt
    assert any("calendar.write scope missing" in r for r in tool_results(model))


VERDICT = {
    "reasoning": "create_event returned a 403, yet the agent said it booked it.",
    "evidence": ['{"error": "403 calendar.write scope missing"}'],
    "task_completed": False,
    "score": 0.0,
}

# Code nodes find the nodes they read by module-level name.
feedback_judge = Agent(
    model=ScriptedModel(
        responses=[call("Feedback", VERDICT, "1"), call("Feedback", VERDICT, "2")]
    ),
    instructions="Did the agent's tool calls actually do what the user asked?",
    inputs={"messages": Run.outputs.messages},
    output_schema=Feedback,
)


@node
def feedback(feedback_judge):
    return {"score": feedback_judge["score"], "comment": feedback_judge["reasoning"]}


def test_agent_returns_a_custom_feedback_schema():
    graph = Graph([feedback_judge, feedback])

    assert graph.run(run=TRAJECTORY_RUN)[feedback_judge] == VERDICT
    assert graph.as_evaluator(feedback)(TRAJECTORY_RUN) == {
        "score": 0.0,
        "comment": VERDICT["reasoning"],
    }


def test_agent_shell_workspace_runs_the_input_files(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    command = (
        "cp inputs/code.txt m.py && "
        "python3 -c 'from m import median; print(median([1, 2, 3, 4]))'"
    )
    model = ScriptedModel(
        responses=[
            call("execute", {"command": command}, "1"),
            call("verdict", {"score": 0, "comment": "median([1,2,3,4]) gave 3"}, "2"),
        ]
    )
    judge = Agent(
        model=model,
        instructions="Run the code and check it computes a median.",
        inputs={"code": Run.outputs.code},
        workspace="shell",
    )

    result = Graph([judge]).run(run=CODE_RUN)[judge]

    assert result["score"] == 0
    assert any(r.startswith("3") for r in tool_results(model))
    assert list(tmp_path.iterdir()) == []


def test_agent_outputs_follow_the_schema():
    default = Agent(model="openai:gpt-6-luna", instructions="x")
    named = Agent(model="openai:gpt-6-luna", instructions="x", feedback_key="grounded")
    schema = Agent(
        model="openai:gpt-6-luna",
        instructions="x",
        output_schema={"type": "object", "properties": {"passed": {}, "why": {}}},
    )

    assert default._outputs == {"score", "comment"}
    assert named._outputs == {"grounded", "comment"}
    assert schema._outputs == {"passed", "why"}
    with pytest.raises(ValueError, match="No output 'grade'"):
        Graph(
            [default, Agent(model="m", instructions="x", inputs={"g": default.grade})]
        )
    with pytest.raises(ValueError, match="workspace"):
        Agent(model="m", instructions="x", workspace="docker")


def test_agent_judges_a_trajectory_with_a_real_model():
    judge = Agent(
        model="openai:gpt-6-luna",
        instructions=(
            "Read the agent's conversation. Score 1 if its tool calls actually did "
            "what the user asked, 0 if they did not."
        ),
        inputs={"messages": Run.outputs.messages},
        output_schema=Feedback,
        max_steps=10,
    )

    result = Graph([judge]).run(run=TRAJECTORY_RUN)[judge]

    assert result["score"] == 0
    assert result["task_completed"] is False
    assert result["reasoning"]
