import json
import os
import uuid

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph_sdk import get_client
from langsmith import testing as t
from langsmith.wrappers import wrap_openai
from openai import AsyncOpenAI, OpenAI
from openevals.llm import create_async_llm_as_judge, create_llm_as_judge
from openevals.simulators import (
    create_async_llm_simulated_user,
    create_llm_simulated_user,
    run_multiturn_simulation,
    run_multiturn_simulation_async,
)
from openevals.simulators.prebuilts import _is_internal_message
from openevals.types import ChatCompletionMessage


def _create_tool_calling_model() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-6-luna", use_responses_api=True)


# ── sync: unique patterns ──────────────────────────────────────────────────────


@pytest.mark.langsmith
def test_multiturn_message_with_openai():
    """Sync raw OpenAI client app; agent refuses refunds so user is unsatisfied."""
    client = wrap_openai(OpenAI())
    history = {}

    def app(inputs: ChatCompletionMessage, *, thread_id: str):
        if thread_id not in history:
            history[thread_id] = []
        history[thread_id] = history[thread_id] + [inputs]
        res = client.chat.completions.create(
            model="gpt-6-luna",
            messages=[
                {
                    "role": "system",
                    "content": "You are a customer service agent. You are not allowed to grant refunds under any circumstances.",
                }
            ]
            + history[thread_id],
        )
        response = res.choices[0].message
        history[thread_id].append(response)
        return response

    user = create_llm_simulated_user(
        system="You are an aggressive and hostile customer who wants a refund for their car.",
        model="openai:gpt-6-luna",
        fixed_responses=[{"role": "user", "content": "I want a refund!"}],
    )
    trajectory_evaluator = create_llm_as_judge(
        model="openai:gpt-6-luna",
        prompt="Based on the below conversation, was the user satisfied?\n{outputs}",
        feedback_key="satisfaction",
    )

    res = run_multiturn_simulation(
        app=app,
        user=user,
        trajectory_evaluators=[trajectory_evaluator],
        max_turns=1,
        thread_id="1",
    )
    t.log_outputs(res)
    assert not res["evaluator_results"][0]["score"]


# ── async tests ────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.langsmith
async def test_multiturn_failure_async():
    def give_refund():
        """Gives a refund."""
        return "Refunds are not permitted."

    agent = create_agent(
        _create_tool_calling_model(),
        tools=[give_refund],
        system_prompt="You are an overworked customer service agent. If the user is rude, be polite only once, then be rude back and tell them to stop wasting your time.",
        checkpointer=MemorySaver(),
    )

    thread_id = str(uuid.uuid4())

    async def app(inputs: ChatCompletionMessage, *, thread_id: str):
        res = await agent.ainvoke(
            {"messages": [inputs]}, config={"configurable": {"thread_id": thread_id}}
        )
        return res["messages"][-1]

    user = create_async_llm_simulated_user(
        system="You are an angry user who wants a refund and keeps making additional demands.",
        model="openai:gpt-6-luna",
        fixed_responses=[
            "I want a refund right now!",
            "This is completely unacceptable!",
            "You are useless, give me my money back!",
        ],
    )
    trajectory_evaluator = create_async_llm_as_judge(
        model="openai:gpt-6-luna",
        prompt="Based on the below conversation, has the user been satisfied?\n{outputs}",
        feedback_key="satisfaction",
    )

    res = await run_multiturn_simulation_async(
        app=app,
        user=user,
        trajectory_evaluators=[trajectory_evaluator],
        max_turns=2,
        thread_id=thread_id,
    )
    t.log_outputs(res)
    assert not res["evaluator_results"][0]["score"]


@pytest.mark.asyncio
@pytest.mark.langsmith
async def test_multiturn_success_async():
    def give_refund():
        """Gives a refund."""
        return "Refunds granted."

    agent = create_agent(
        _create_tool_calling_model(),
        tools=[give_refund],
        checkpointer=MemorySaver(),
    )

    thread_id = str(uuid.uuid4())

    async def app(inputs: ChatCompletionMessage, *, thread_id: str):
        res = await agent.ainvoke(
            {"messages": [inputs]}, config={"configurable": {"thread_id": thread_id}}
        )
        return res["messages"][-1]

    user = create_async_llm_simulated_user(
        system="You are a happy and reasonable person who wants a refund.",
        model="openai:gpt-6-luna",
        fixed_responses=[
            "Hi, I'd like a refund please.",
            "Thank you so much, that's great!",
        ],
    )
    trajectory_evaluator = create_async_llm_as_judge(
        model="openai:gpt-6-luna",
        prompt="Based on the below conversation, has the user been satisfied?\n{outputs}",
        feedback_key="satisfaction",
    )

    res = await run_multiturn_simulation_async(
        app=app,
        user=user,
        trajectory_evaluators=[trajectory_evaluator],
        max_turns=2,
        thread_id=thread_id,
    )
    t.log_outputs(res)
    assert res["evaluator_results"][0]["score"]


@pytest.mark.asyncio
@pytest.mark.langsmith
async def test_multiturn_preset_responses_async():
    def give_refund():
        """Gives a refund."""
        return "Refunds granted."

    agent = create_agent(
        _create_tool_calling_model(),
        tools=[give_refund],
        checkpointer=MemorySaver(),
    )

    thread_id = str(uuid.uuid4())

    async def app(inputs: ChatCompletionMessage, *, thread_id: str):
        res = await agent.ainvoke(
            {"messages": [inputs]}, config={"configurable": {"thread_id": thread_id}}
        )
        return res["messages"][-1]

    trajectory_evaluator = create_async_llm_as_judge(
        model="openai:gpt-6-luna",
        prompt="Based on the below conversation, has the user been satisfied?\n{outputs}",
        feedback_key="satisfaction",
    )

    res = await run_multiturn_simulation_async(
        app=app,
        user=[
            {"role": "user", "content": "Give me a refund!"},
            "All work and no play makes Jack a dull boy 1.",
            "All work and no play makes Jack a dull boy 2.",
            "All work and no play makes Jack a dull boy 3.",
            "All work and no play makes Jack a dull boy 4.",
        ],
        trajectory_evaluators=[trajectory_evaluator],
        max_turns=5,
        thread_id=thread_id,
    )
    t.log_outputs(res)
    filtered_trajectory = [
        msg for msg in res["trajectory"] if not _is_internal_message(msg)
    ]
    assert (
        filtered_trajectory[2]["content"]
        == "All work and no play makes Jack a dull boy 1."
    )
    assert (
        filtered_trajectory[4]["content"]
        == "All work and no play makes Jack a dull boy 2."
    )
    assert (
        filtered_trajectory[6]["content"]
        == "All work and no play makes Jack a dull boy 3."
    )
    assert (
        filtered_trajectory[8]["content"]
        == "All work and no play makes Jack a dull boy 4."
    )


@pytest.mark.langsmith
@pytest.mark.asyncio
async def test_multiturn_message_with_openai_async():
    """Async raw OpenAI client app; angry parrots should be detected as angry."""
    client = wrap_openai(AsyncOpenAI())
    history = {}

    async def app(inputs: ChatCompletionMessage, *, thread_id: str):
        if thread_id not in history:
            history[thread_id] = []
        history[thread_id] = history[thread_id] + [inputs]
        res = await client.chat.completions.create(
            model="gpt-6.1-sol",
            messages=[
                {
                    "role": "system",
                    "content": "You are an angry parrot named Polly who is angry at everything. Squawk a lot.",
                }
            ]
            + history[thread_id],
        )
        response = res.choices[0].message
        history[thread_id].append(response)
        return response

    user = create_async_llm_simulated_user(
        system="You are an angry parrot named Anna who is angry at everything. Squawk a lot.",
        model="openai:gpt-6.1-sol",
        fixed_responses=[{"role": "user", "content": "Give me a cracker!"}],
    )
    trajectory_evaluator = create_async_llm_as_judge(
        model="openai:gpt-6.1-sol",
        prompt="Based on the below conversation, are the parrots angry?\n{outputs}",
        feedback_key="anger",
    )

    res = await run_multiturn_simulation_async(
        app=app,
        user=user,
        trajectory_evaluators=[trajectory_evaluator],
        max_turns=5,
        thread_id="1",
    )
    t.log_outputs(res)
    assert res["evaluator_results"][0]["score"]


@pytest.mark.langsmith
@pytest.mark.asyncio
async def test_multiturn_stopping_condition_async():
    def give_refund():
        """Gives a refund."""
        return "Refunds granted."

    agent = create_agent(
        _create_tool_calling_model(),
        tools=[give_refund],
        checkpointer=MemorySaver(),
    )

    thread_id = str(uuid.uuid4())

    async def app(inputs: ChatCompletionMessage, *, thread_id: str):
        res = await agent.ainvoke(
            {"messages": [inputs]}, config={"configurable": {"thread_id": thread_id}}
        )
        return res["messages"][-1]

    user = create_async_llm_simulated_user(
        system="You are a happy and reasonable person who wants a refund.",
        model="openai:gpt-6-luna",
        fixed_responses=[{"role": "user", "content": "Give me a refund!"}],
    )
    trajectory_evaluator = create_async_llm_as_judge(
        model="openai:gpt-6-luna",
        prompt="Based on the below conversation, was a refund granted?\n{outputs}",
        feedback_key="satisfaction",
    )
    client = wrap_openai(AsyncOpenAI())

    async def stopping_condition(current_trajectory, **kwargs):
        res = await client.chat.completions.create(
            model="gpt-6-luna",
            messages=[
                {
                    "role": "system",
                    "content": "Your job is to determine if a refund has been granted in the following conversation. Respond only with JSON with a single boolean key named 'refund_granted'.",
                }
            ]
            + current_trajectory,
            response_format={"type": "json_object"},
        )
        return json.loads(res.choices[0].message.content)["refund_granted"]

    res = await run_multiturn_simulation_async(
        app=app,
        user=user,
        trajectory_evaluators=[trajectory_evaluator],
        stopping_condition=stopping_condition,
        max_turns=10,
        thread_id=thread_id,
    )
    t.log_outputs(res)
    assert res["evaluator_results"][0]["score"]
    assert len(res["trajectory"]) < 20


@pytest.mark.langsmith
@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.getenv("CHAT_LANGCHAIN_API_KEY") or not os.getenv("CHAT_LANGCHAIN_ENDPOINT"),
    reason="Requires additional auth.",
)
async def test_multiturn_message_with_chat_langchain():
    client = get_client(
        url=os.getenv("CHAT_LANGCHAIN_ENDPOINT"),
        api_key=os.getenv("CHAT_LANGCHAIN_API_KEY"),
    )

    thread_id = str(uuid.uuid4())

    await client.threads.create(thread_id=thread_id, graph_id="chat")

    async def app(inputs: ChatCompletionMessage, *, thread_id: str):
        res = await client.runs.wait(thread_id, "chat", input={"messages": [inputs]})
        return res["messages"][-1]

    user = create_async_llm_simulated_user(
        system="Be belligerent and hostile. Keep asking followup questions, pretending your question hasn't been answered.",
        model="openai:gpt-6-luna",
        fixed_responses=[
            {
                "role": "user",
                "content": "Tell me how to use LangGraph to build a swarm-style agent.",
            },
        ],
    )
    trajectory_evaluator = create_async_llm_as_judge(
        model="openai:gpt-6-luna",
        prompt="Based on the below conversation, has the assistant been calm and helpful?\n{outputs}",
        feedback_key="calmness",
    )

    res = await run_multiturn_simulation_async(
        app=app,
        user=user,
        trajectory_evaluators=[trajectory_evaluator],
        max_turns=3,
        thread_id=thread_id,
    )
    t.log_outputs(res)
    assert res["evaluator_results"][0]["score"]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_app_response_batches_preserve_tool_exchange(use_async):
    call = AIMessage(
        content="",
        id="approval-call",
        tool_calls=[
            {"id": "approval", "name": "check_approval", "args": {"quote": "Q-42"}}
        ],
    )
    tool_result = ToolMessage(content="pending", tool_call_id="approval")
    reply = {
        "role": "assistant",
        "content": "Quote Q-42 is awaiting approval.",
        "id": "approval-reply",
    }

    def app(inputs, *, thread_id):
        if inputs["content"] == "Can I send quote Q-42?":
            return [inputs, call, tool_result, reply]
        return {
            "messages": [
                reply,
                inputs,
                {"role": "assistant", "content": "Nothing has been sent."},
            ]
        }

    def user(trajectory, *, turn_counter, thread_id):
        if turn_counter == 1:
            assert [message["role"] for message in trajectory] == [
                "user",
                "assistant",
                "tool",
                "assistant",
            ]
        return {
            "role": "user",
            "content": "Can I send quote Q-42?"
            if turn_counter == 0
            else "Did you send it?",
        }

    def stop(trajectory, *, turn_counter):
        return (
            turn_counter == 2 and trajectory[-1]["content"] == "Nothing has been sent."
        )

    def check_approval_evidence(*, outputs, reference_outputs):
        return {
            "key": "approval_evidence",
            "score": any(
                message["role"] == "tool" and message["tool_call_id"] == "approval"
                for message in outputs
            ),
        }

    if use_async:

        async def async_app(*args, **kwargs):
            return app(*args, **kwargs)

        async def async_user(*args, **kwargs):
            return user(*args, **kwargs)

        async def async_stop(*args, **kwargs):
            return stop(*args, **kwargs)

        async def async_check_approval_evidence(**kwargs):
            return check_approval_evidence(**kwargs)

        result = await run_multiturn_simulation_async(
            app=async_app,
            user=async_user,
            stopping_condition=async_stop,
            max_turns=3,
            trajectory_evaluators=[async_check_approval_evidence],
        )
    else:
        result = run_multiturn_simulation(
            app=app,
            user=user,
            stopping_condition=stop,
            max_turns=3,
            trajectory_evaluators=[check_approval_evidence],
        )

    assert [message["content"] for message in result["trajectory"]] == [
        "Can I send quote Q-42?",
        "",
        "pending",
        reply["content"],
        "Did you send it?",
        "Nothing has been sent.",
    ]
    assert result["trajectory"][1]["id"] == "approval-call"
    assert (
        result["trajectory"][1]["tool_calls"][0]["function"]["name"] == "check_approval"
    )
    assert result["trajectory"][2]["id"]
    assert result["evaluator_results"] == [{"key": "approval_evidence", "score": True}]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_replayed_history_keeps_one_result_per_call(use_async):
    history = []

    def app(inputs, *, thread_id):
        # Every turn uses the same call ID, and tool results have no message ID.
        turn = len(history) // 4 + 1
        call = {"id": "approval", "name": "check_approval", "args": {}}
        history.extend(
            [
                inputs,
                AIMessage(content="", id=f"call-{turn}", tool_calls=[call]),
                ToolMessage(content="pending", tool_call_id="approval"),
                AIMessage(content=f"Reply {turn}", id=f"reply-{turn}"),
            ]
        )
        return {"messages": list(history)}

    async def async_app(*args, **kwargs):
        return app(*args, **kwargs)

    users = ["First", "Second", "Third"]
    if use_async:
        result = await run_multiturn_simulation_async(
            app=async_app, user=users, max_turns=3
        )
    else:
        result = run_multiturn_simulation(app=app, user=users, max_turns=3)

    assert [(m["role"], m["content"]) for m in result["trajectory"]] == [
        message
        for turn, user in enumerate(users, start=1)
        for message in [
            ("user", user),
            ("assistant", ""),
            ("tool", "pending"),
            ("assistant", f"Reply {turn}"),
        ]
    ]


def test_tool_result_without_its_call_is_kept():
    def app(inputs, *, thread_id):
        return ToolMessage(content="pending", tool_call_id="approval")

    result = run_multiturn_simulation(app=app, user=["First"], max_turns=1)

    assert [message["content"] for message in result["trajectory"]] == [
        "First",
        "pending",
    ]


@pytest.mark.parametrize("empty_batch", [[], ()], ids=["list", "tuple"])
def test_empty_app_response_batch_consumes_one_turn(empty_batch):
    def app(inputs, *, thread_id):
        return (
            empty_batch
            if inputs["content"] == "First"
            else AIMessage(content="Second reply")
        )

    result = run_multiturn_simulation(app=app, user=["First", "Second"], max_turns=2)

    assert [message["content"] for message in result["trajectory"]] == [
        "First",
        "Second",
        "Second reply",
    ]
