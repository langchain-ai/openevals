from unittest.mock import patch

from openevals.graph import LLM, Graph
from pydantic import BaseModel, computed_field


def test_graph_passes_inherited_and_computed_judge_fields():
    class Grade(BaseModel):
        score: int

    class Review(Grade):
        @computed_field
        @property
        def passed(self) -> bool:
            return self.score > 0

    judge = LLM(model="judge", prompt="Grade the answer", output_schema=Review)
    summary = LLM(
        model="summary",
        prompt="Score {{score}}, passed {{passed}}",
        inputs={"score": judge.score, "passed": judge.passed},
    )
    evaluate = Graph([judge, summary]).as_evaluator(summary)

    with patch("langchain.chat_models.init_chat_model") as init_model:
        invoke = init_model.return_value.with_structured_output.return_value.invoke
        invoke.side_effect = [Review(score=1), {"score": True}]
        assert evaluate({}) == {"score": True}
        invoke.assert_called_with([{"role": "user", "content": "Score 1, passed True"}])
