from __future__ import annotations

import pytest

import openevals.graph
import openevals.graph as graph_mod
from openevals.graph import Example, Graph, Run, Thread, Trajectory, node
from openevals.graph import Run as EvalRun


def test_postponed_annotations_marker_overrides_context_param_name() -> None:
    @node
    def grade(example: Run) -> dict[str, bool]:
        return {"score": example.outputs.answer == "Paris"}

    graph = Graph([grade])
    run_payload = {"outputs": {"answer": "Paris"}}
    example_payload = {"outputs": {"answer": "Lutetia"}}

    assert graph.run(run=run_payload, example=example_payload)[grade] == {"score": True}
    evaluate = graph.as_evaluator(grade)
    assert evaluate(run_payload, example_payload) == {"score": True}


def test_postponed_annotations_all_four_markers_with_custom_names() -> None:
    @node
    def inspect_all(
        r: Run,
        t: Thread,
        tr: Trajectory,
        ex: Example,
    ) -> dict[str, str]:
        return {
            "score": f"{r.v}:{t.v}:{tr.v}:{ex.v}",
        }

    graph = Graph([inspect_all])
    result = graph.run(
        run={"v": "R"},
        thread={"v": "T"},
        trajectory={"v": "TR"},
        example={"v": "EX"},
    )
    assert result[inspect_all] == {"score": "R:T:TR:EX"}


def test_postponed_annotations_aliases_and_module_qualified_markers() -> None:
    @node
    def aliased(sample: EvalRun) -> dict[str, str]:
        return {"score": sample.outputs.answer}

    @node
    def module_aliased(example: graph_mod.Run) -> dict[str, str]:
        return {"score": example.outputs.answer}

    @node
    def fully_qualified(run: openevals.graph.Example) -> dict[str, str]:
        return {"score": run.outputs.answer}

    run_payload = {"outputs": {"answer": "from-run"}}
    example_payload = {"outputs": {"answer": "from-example"}}

    assert Graph([aliased]).as_evaluator(aliased)(run_payload, example_payload) == {
        "score": "from-run"
    }
    assert Graph([module_aliased]).as_evaluator(module_aliased)(
        run_payload, example_payload
    ) == {"score": "from-run"}
    assert Graph([fully_qualified]).as_evaluator(fully_qualified)(
        run_payload, example_payload
    ) == {"score": "from-example"}


def test_postponed_annotations_local_import_alias() -> None:
    from openevals.graph import Example as LocalExample

    @node
    def grade(run: LocalExample) -> dict[str, str]:
        return {"score": run.outputs.answer}

    evaluate = Graph([grade]).as_evaluator(grade)
    assert evaluate(
        {"outputs": {"answer": "from-run"}},
        {"outputs": {"answer": "from-example"}},
    ) == {"score": "from-example"}


def test_postponed_annotations_leaves_unrelated_annotations_alone() -> None:
    @node
    def grade(
        run: NonExistentType,  # noqa: F821
        threshold: AlsoNonExistent = 1,  # noqa: F821
    ) -> UnknownReturn:  # noqa: F821
        return {"score": run.outputs.count >= threshold}

    evaluate = Graph([grade]).as_evaluator(grade)
    assert evaluate({"outputs": {"count": 2}}, {"outputs": {"count": 0}}) == {
        "score": True
    }


def test_postponed_annotations_unknown_param_still_raises() -> None:
    @node
    def broken(sample: NotAMarker) -> dict[str, bool]:  # noqa: F821
        return {"score": bool(sample)}

    with pytest.raises(ValueError, match="'sample' is not a context or a listed node"):
        Graph([broken])


def test_postponed_annotations_local_shadowing_does_not_match_global_marker() -> None:
    class Run:
        pass

    @node
    def grade(example: Run) -> dict[str, str]:
        return {"score": example.outputs.answer}

    evaluate = Graph([grade]).as_evaluator(grade)
    assert evaluate(
        {"outputs": {"answer": "from-run"}},
        {"outputs": {"answer": "from-example"}},
    ) == {"score": "from-example"}


def test_postponed_annotations_does_not_retain_unrelated_locals() -> None:
    unrelated_payload = object()

    @node
    def grade(sample: EvalRun) -> dict[str, str]:
        return {"score": sample.outputs.answer}

    assert "unrelated_payload" not in grade._local_ns
    assert unrelated_payload not in grade._local_ns.values()


def test_postponed_annotations_custom_eq_shadow_does_not_raise() -> None:
    class RaisingEq:
        def __eq__(self, _other: object) -> bool:
            raise RuntimeError("custom __eq__ should not be invoked")

    Run = RaisingEq()  # noqa: F841

    @node
    def grade(example: Run) -> dict[str, str]:
        return {"score": example.outputs.answer}

    evaluate = Graph([grade]).as_evaluator(grade)
    assert evaluate(
        {"outputs": {"answer": "from-run"}},
        {"outputs": {"answer": "from-example"}},
    ) == {"score": "from-example"}
