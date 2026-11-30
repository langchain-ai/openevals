import json
import httpx
import pytest
from openai import OpenAI
from openevals.llm import create_llm_as_judge, _construct_default_output_json_schema


def test_continuous_schema_has_bounds():
    schema, desc = _construct_default_output_json_schema(continuous=True)
    score_prop = schema["properties"]["score"]
    assert score_prop["type"] == "number"
    assert score_prop["minimum"] == 0.0
    assert score_prop["maximum"] == 1.0


def test_continuous_score_rejects_out_of_range():
    def respond(request):
        return httpx.Response(
            200,
            json={
                "id": "mock-id",
                "object": "chat.completion",
                "created": 0,
                "model": "offline-judge",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"score": 2.0}),
                            "refusal": None,
                        },
                    }
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        client = OpenAI(api_key="mock-key", http_client=http_client, max_retries=0)
        evaluator = create_llm_as_judge(
            prompt="Rate {outputs} between 0 and 1.",
            judge=client,
            model="offline-judge",
            continuous=True,
            use_reasoning=False,
        )
        with pytest.raises(ValueError, match="out of bounds"):
            evaluator(outputs="example")


def test_continuous_score_accepts_valid_range():
    def respond(request):
        return httpx.Response(
            200,
            json={
                "id": "mock-id",
                "object": "chat.completion",
                "created": 0,
                "model": "offline-judge",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"score": 0.75}),
                            "refusal": None,
                        },
                    }
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        client = OpenAI(api_key="mock-key", http_client=http_client, max_retries=0)
        evaluator = create_llm_as_judge(
            prompt="Rate {outputs} between 0 and 1.",
            judge=client,
            model="offline-judge",
            continuous=True,
            use_reasoning=False,
        )
        res = evaluator(outputs="example")
        assert res["score"] == 0.75
