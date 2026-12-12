import sys
import tempfile
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import Field

from openevals.graph import Agent, Graph, Run

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="deepagents needs Python 3.11+"
)

RUN = {
    "inputs": {"task": "Write median(xs)."},
    "outputs": {
        "code": "def median(xs):\n    s = sorted(xs)\n    return s[len(s) // 2]\n"
    },
}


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
            call("read_file", {"file_path": "/inputs/code.txt"}, "1"),
            call("verdict", {"score": 0, "comment": "even lengths are wrong"}, "2"),
        ],
    )
    judge = Agent(
        model=model,
        instructions="Task: {{task}}. Is the code correct?",
        inputs={"task": Run.inputs.task, "code": Run.outputs.code},
    )
    evaluator = Graph([judge]).as_evaluator(judge)

    assert evaluator(RUN) == {"score": 0, "comment": "even lengths are wrong"}
    prompt = next(m.content for m in model.seen[0] if m.type == "human")
    assert "Task: Write median(xs)." in prompt
    assert "/inputs/code.txt" in prompt
    assert "/inputs/task" not in prompt
    assert any("return s[len(s) // 2]" in r for r in tool_results(model))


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
        ],
    )
    judge = Agent(
        model=model,
        instructions="Run the code and check it.",
        inputs={"code": Run.outputs.code},
        workspace="shell",
    )

    result = Graph([judge]).run(run=RUN)[judge]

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


def test_agent_judges_with_a_real_model():
    judge = Agent(
        model="openai:gpt-6-luna",
        instructions=(
            "The user asked: {{task}}. Score 1 if the code in the files is a "
            "correct median for every non-empty list of numbers, else 0."
        ),
        inputs={"task": Run.inputs.task, "code": Run.outputs.code},
        max_steps=10,
    )

    result = Graph([judge]).as_evaluator(judge)(RUN)

    assert result["score"] == 0
    assert result["comment"]
