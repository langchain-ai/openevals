from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import pytest

import openevals.graph
import openevals.graph as og
from openevals.graph import (
    Example,
    Graph,
    Run,
    Thread,
    Trajectory,
    node,
)
from openevals.graph import (
    Example as ExampleAlias,
)
from openevals.graph import (
    Run as RunAlias,
)

if TYPE_CHECKING:

    class MissingExtractOutput:
        answer: str

    class MissingReturnType:
        score: bool


class _MarkerNamespace:
    RUN = Run
    EXAMPLE = Example


@node
def _grade_example_as_run(example: Run):
    return {"score": example.outputs.answer == "Paris"}


@node
def _grade_all_markers_non_context_names(
    sample: Run,
    ref: Example,
    conv: Thread,
    steps: Trajectory,
):
    return {
        "score": (
            sample.outputs.answer == "run-answer"
            and ref.outputs.answer == "example-answer"
            and conv.id == "thread-1"
            and steps.count == 3
        )
    }


@node
def _grade_swapped_context_names(
    example: Run,
    run: Example,
    thread: Trajectory,
    trajectory: Thread,
):
    return {
        "score": (
            example.outputs.answer == "run-answer"
            and run.outputs.answer == "example-answer"
            and thread.count == 3
            and trajectory.id == "thread-1"
        )
    }


@node
def _grade_aliased_and_qualified(
    a: RunAlias,
    b: ExampleAlias,
    c: og.Thread,
    d: openevals.graph.Trajectory,
    e: _MarkerNamespace.RUN,
    f: _MarkerNamespace.EXAMPLE,
):
    return {
        "score": (
            a.outputs.answer == "run-answer"
            and b.outputs.answer == "example-answer"
            and c.id == "thread-1"
            and d.count == 3
            and e.outputs.answer == "run-answer"
            and f.outputs.answer == "example-answer"
        )
    }


@node
def _grade_quoted_marker(example: "Run"):  # noqa: UP037
    return {"score": example.outputs.answer == "Paris"}


@node
def _grade_late_module_alias(example: _LateRunAlias):
    return {"score": example.outputs.answer == "Paris"}


_LateRunAlias = Run


@node
def _extract_answer(sample: Run) -> dict[str, str]:
    return {"answer": sample.outputs.answer}


@node
def _grade_with_unresolvable_type_checking_annotations(
    _extract_answer: MissingExtractOutput,
    example: Run,
    threshold: MissingReturnType | None = None,
) -> MissingReturnType:
    assert threshold is None
    return {"score": _extract_answer["answer"] == example.outputs.answer == "Paris"}


def _plain_module_grade(example: Run):
    return {"score": example.outputs.answer == "Paris"}


def _identity_decorator(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


@node
@_identity_decorator
def _wrapped_grade(example: Run):
    return {"score": example.outputs.answer == "Paris"}


def test_postponed_run_marker_on_example_param_grades_run_not_reference():
    evaluate = Graph([_grade_example_as_run]).as_evaluator(_grade_example_as_run)

    result = evaluate(
        {"outputs": {"answer": "Paris"}},
        {"outputs": {"answer": "Lutetia"}},
    )

    assert result == {"score": True}


def test_postponed_all_markers_with_non_context_names():
    graph = Graph([_grade_all_markers_non_context_names])

    results = graph.run(
        run={"outputs": {"answer": "run-answer"}},
        example={"outputs": {"answer": "example-answer"}},
        thread={"id": "thread-1"},
        trajectory={"count": 3},
    )

    assert results[_grade_all_markers_non_context_names] == {"score": True}


def test_postponed_swapped_context_names_follow_markers():
    graph = Graph([_grade_swapped_context_names])

    results = graph.run(
        run={"outputs": {"answer": "run-answer"}},
        example={"outputs": {"answer": "example-answer"}},
        thread={"id": "thread-1"},
        trajectory={"count": 3},
    )

    assert results[_grade_swapped_context_names] == {"score": True}


def test_postponed_aliased_and_module_qualified_markers():
    graph = Graph([_grade_aliased_and_qualified])

    results = graph.run(
        run={"outputs": {"answer": "run-answer"}},
        example={"outputs": {"answer": "example-answer"}},
        thread={"id": "thread-1"},
        trajectory={"count": 3},
    )

    assert results[_grade_aliased_and_qualified] == {"score": True}


def test_postponed_explicitly_quoted_marker_and_late_module_alias():
    eval_quoted = Graph([_grade_quoted_marker]).as_evaluator(_grade_quoted_marker)
    eval_late = Graph([_grade_late_module_alias]).as_evaluator(_grade_late_module_alias)

    run = {"outputs": {"answer": "Paris"}}
    example = {"outputs": {"answer": "Lutetia"}}

    assert eval_quoted(run, example) == {"score": True}
    assert eval_late(run, example) == {"score": True}


def test_postponed_markers_survive_unresolvable_type_checking_annotations():
    graph = Graph([_extract_answer, _grade_with_unresolvable_type_checking_annotations])
    evaluate = graph.as_evaluator(_grade_with_unresolvable_type_checking_annotations)

    result = evaluate(
        {"outputs": {"answer": "Paris"}},
        {"outputs": {"answer": "Lutetia"}},
    )

    assert result == {"score": True}


def test_postponed_markers_in_local_and_nested_scopes():
    def build_local_evaluator():
        from openevals.graph import Example as LocalExample
        from openevals.graph import Run as LocalRun

        @node
        def grade(example: LocalRun, ref: LocalExample):
            return {
                "score": (
                    example.outputs.answer == "Paris"
                    and ref.outputs.answer == "Lutetia"
                )
            }

        @node()
        def grade_called_decorator(sample: LocalRun):
            return {"score": sample.outputs.answer == "Paris"}

        def inner():
            @node
            def nested_grade(example: LocalRun):
                return {"score": example.outputs.answer == "Paris"}

            return Graph([nested_grade]).as_evaluator(nested_grade)

        return (
            Graph([grade]).as_evaluator(grade),
            Graph([grade_called_decorator]).as_evaluator(grade_called_decorator),
            inner(),
        )

    eval_local, eval_called, eval_nested = build_local_evaluator()
    run = {"outputs": {"answer": "Paris"}}
    example = {"outputs": {"answer": "Lutetia"}}

    assert eval_local(run, example) == {"score": True}
    assert eval_called(run, example) == {"score": True}
    assert eval_nested(run, example) == {"score": True}


def test_postponed_markers_in_class_body_scope():
    class _ScopedEvaluators:
        ClassRun = Run

        @node
        def grade(example: ClassRun):
            return {"score": example.outputs.answer == "Paris"}

    evaluate = Graph([_ScopedEvaluators.grade]).as_evaluator(_ScopedEvaluators.grade)
    result = evaluate(
        {"outputs": {"answer": "Paris"}},
        {"outputs": {"answer": "Lutetia"}},
    )
    assert result == {"score": True}


def test_postponed_wrapped_function_uses_unwrapped_globals():
    # Define the wrapper in a namespace that does not have `Run` in its globals.
    wrapper_ns: dict[str, Any] = {"functools": functools}
    exec(  # noqa: S102
        """
def foreign_decorator(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)
    return wrapper
""",
        wrapper_ns,
    )
    foreign_wrapped = node(wrapper_ns["foreign_decorator"](_plain_module_grade))

    for grade_node in (_wrapped_grade, foreign_wrapped):
        evaluate = Graph([grade_node]).as_evaluator(grade_node)
        result = evaluate(
            {"outputs": {"answer": "Paris"}},
            {"outputs": {"answer": "Lutetia"}},
        )
        assert result == {"score": True}


def test_postponed_markers_in_method_inside_function_and_closure():
    def outer():
        from openevals.graph import Run as OuterRun

        class Builder:
            def build(self):
                @node
                def grade(example: OuterRun):
                    return {"score": example.outputs.answer == "Paris"}

                return Graph([grade]).as_evaluator(grade)

        def closure_grade(example: OuterRun):
            assert OuterRun is Run
            return {"score": example.outputs.answer == "Paris"}

        return Builder().build(), closure_grade

    eval_from_method, closure_fn = outer()
    # `outer()` has exited; `closure_fn` still carries `OuterRun` in its closure.
    closure_node = node(closure_fn)
    eval_from_closure = Graph([closure_node]).as_evaluator(closure_node)

    run = {"outputs": {"answer": "Paris"}}
    example = {"outputs": {"answer": "Lutetia"}}
    assert eval_from_method(run, example) == {"score": True}
    assert eval_from_closure(run, example) == {"score": True}


def test_postponed_non_marker_class_named_run_at_module_level():
    ns: dict[str, Any] = {"Graph": Graph, "node": node}
    exec(  # noqa: S102
        """
from __future__ import annotations

class Run:
    pass

@node
def grade(example: Run):
    return {"score": example.outputs.answer == "Lutetia"}

@node
def bad(sample: Run):
    return {"score": True}
""",
        ns,
    )
    evaluate = Graph([ns["grade"]]).as_evaluator(ns["grade"])
    assert evaluate(
        {"outputs": {"answer": "Paris"}},
        {"outputs": {"answer": "Lutetia"}},
    ) == {"score": True}
    with pytest.raises(ValueError, match="'sample' is not a context or a listed node"):
        Graph([ns["bad"]])


def test_local_shadowing_of_run_name_is_not_treated_as_marker():
    class Run:  # Shadows module-level openevals.graph.Run
        pass

    @node
    def grade_shadowed_context_param(example: Run):
        return {"score": example.outputs.answer == "Lutetia"}

    @node
    def grade_shadowed_custom_param(sample: Run):
        return {"score": sample.outputs.answer == "Paris"}

    evaluate = Graph([grade_shadowed_context_param]).as_evaluator(
        grade_shadowed_context_param
    )
    assert evaluate(
        {"outputs": {"answer": "Paris"}},
        {"outputs": {"answer": "Lutetia"}},
    ) == {"score": True}

    with pytest.raises(ValueError, match="'sample' is not a context or a listed node"):
        Graph([grade_shadowed_custom_param])


def test_helper_local_variable_does_not_shadow_module_level_function():
    def wrap_node(fn):
        Run = object()  # noqa: F841 - unrelated local in caller
        return node(fn)

    wrapped = wrap_node(_plain_module_grade)
    evaluate = Graph([wrapped]).as_evaluator(wrapped)
    assert evaluate(
        {"outputs": {"answer": "Paris"}},
        {"outputs": {"answer": "Lutetia"}},
    ) == {"score": True}


def test_unrelated_and_non_marker_annotations_do_not_evaluate_or_misbind():
    called = False

    def boom():
        nonlocal called
        called = True
        raise AssertionError("annotation expression must not be executed")

    @node
    def grade_path_ref(example: Run.outputs):
        return {"score": example.outputs.answer == "Lutetia"}

    @node
    def grade_unrelated_annotations(
        run: dict[str, Any],
        example: boom(),
        ctx: "not valid python",
    ):
        return {
            "score": (
                run.outputs.answer == "Paris"
                and example.outputs.answer == "Lutetia"
                and ctx.run["outputs"]["answer"] == "Paris"
            )
        }

    eval_path = Graph([grade_path_ref]).as_evaluator(grade_path_ref)
    assert eval_path(
        {"outputs": {"answer": "Paris"}},
        {"outputs": {"answer": "Lutetia"}},
    ) == {"score": True}

    eval_unrelated = Graph([grade_unrelated_annotations]).as_evaluator(
        grade_unrelated_annotations
    )
    assert eval_unrelated(
        {"outputs": {"answer": "Paris"}},
        {"outputs": {"answer": "Lutetia"}},
    ) == {"score": True}
    assert called is False


def test_live_annotations_without_future_import_still_work():
    ns: dict[str, Any] = {"Graph": Graph, "Run": Run, "node": node}
    code = compile(
        """
@node
def grade(example: Run):
    return {"score": example.outputs.answer == "Paris"}

evaluate = Graph([grade]).as_evaluator(grade)
""",
        "<live-annotations>",
        "exec",
        dont_inherit=True,
    )
    exec(code, ns)  # noqa: S102
    assert ns["grade"]._fn.__annotations__["example"] is Run
    assert ns["evaluate"](
        {"outputs": {"answer": "Paris"}},
        {"outputs": {"answer": "Lutetia"}},
    ) == {"score": True}
