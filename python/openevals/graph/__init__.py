"""Evaluators built as a graph of nodes. Experimental."""

from __future__ import annotations

import ast
import inspect
import re
from types import SimpleNamespace
from typing import Any, Callable, Optional, Union

from langchain_core.decisions import BaseDecisionModel, Choice, Noul, Question, Score
from langchain_core.messages import BaseMessage
from langsmith import traceable

__all__ = [
    "Run",
    "Thread",
    "Trajectory",
    "Example",
    "node",
    "LLM",
    "DecisionModel",
    "Noul",
    "Score",
    "Choice",
    "Graph",
]


class _Ref:
    """A path into the evaluated context (`Run.outputs.answer`) or a node's outputs."""

    def __init__(self, root: Any, *path: str) -> None:
        self._root, self._path = root, path

    def __getattr__(self, name: str) -> "_Ref":
        if name.startswith("_"):
            raise AttributeError(name)
        return _Ref(self._root, *self._path, name)

    def _resolve(self, ctx: Any, results: dict) -> Any:
        value = (
            results[self._root] if self._root in results else _context(ctx, self._root)
        )
        for key in self._path:
            value = value[key]
        return value


Run, Thread, Trajectory = _Ref("run"), _Ref("thread"), _Ref("trajectory")
Example = _Ref("example")
_CONTEXT_MARKERS = (Run, Thread, Trajectory, Example)
_CONTEXT_NAMES = {"run", "thread", "trajectory", "example", "ctx"}


def _context_marker(value: Any) -> _Ref | None:
    for marker in _CONTEXT_MARKERS:
        if value is marker:
            return marker
    return None


def _annotation_path(annotation: str) -> list[str] | None:
    try:
        expr = ast.parse(annotation.strip(), mode="eval").body
    except SyntaxError:
        return None
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        try:
            expr = ast.parse(expr.value.strip(), mode="eval").body
        except SyntaxError:
            return None
    parts: list[str] = []
    while isinstance(expr, ast.Attribute):
        parts.append(expr.attr)
        expr = expr.value
    if not isinstance(expr, ast.Name):
        return None
    parts.append(expr.id)
    parts.reverse()
    return parts


def _annotation_roots(fn: Callable[..., Any]) -> set[str]:
    names: set[str] = set()
    for param in inspect.signature(fn).parameters.values():
        if param.default is not param.empty or not isinstance(param.annotation, str):
            continue
        path = _annotation_path(param.annotation)
        if path:
            names.add(path[0])
    return names


def _match_scope(frame: Any, scope_qualname: str, scope_name: str) -> bool:
    frame_qualname = getattr(frame.f_code, "co_qualname", None)
    if frame_qualname is not None:
        return frame_qualname == scope_qualname
    return frame.f_code.co_name == scope_name


def _enclosing_locals(fn: Callable[..., Any], names: set[str]) -> dict[str, Any]:
    if not names:
        return {}
    target = inspect.unwrap(fn)
    local_ns: dict[str, Any] = {}
    code = getattr(target, "__code__", None)
    fn_globals = getattr(target, "__globals__", None)
    qualname = getattr(target, "__qualname__", "")
    if code is not None and fn_globals is not None:
        parts = qualname.split(".")[:-1]
        expected = [
            (".".join(parts[: i + 1]), parts[i])
            for i in range(len(parts) - 1, -1, -1)
            if parts[i] != "<locals>"
        ]
        frame = inspect.currentframe()
        try:
            idx = 0
            frame = frame.f_back if frame is not None else None
            while frame is not None and len(local_ns) < len(names):
                if (
                    frame.f_globals is fn_globals
                    and frame.f_code.co_filename == code.co_filename
                ):
                    if not expected:
                        if frame.f_code.co_name == "<module>":
                            if frame.f_locals is not frame.f_globals:
                                for name in names:
                                    if name in frame.f_locals:
                                        local_ns[name] = frame.f_locals[name]
                            break
                    else:
                        for j in range(idx, len(expected)):
                            if _match_scope(frame, *expected[j]):
                                for name in names:
                                    if name not in local_ns and name in frame.f_locals:
                                        local_ns[name] = frame.f_locals[name]
                                idx = j + 1
                                break
                        if idx >= len(expected):
                            break
                frame = frame.f_back
        finally:
            del frame
    closure = getattr(target, "__closure__", None)
    if code is not None and closure:
        for var, cell in zip(code.co_freevars, closure):
            if var in names and var not in local_ns:
                try:
                    local_ns[var] = cell.cell_contents
                except ValueError:
                    pass
    return local_ns


class _Mapping(dict):
    """A dict whose keys also read as attributes, like `run.outputs.answer`."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def _readable(value: Any) -> Any:
    if isinstance(value, dict):
        return _Mapping({key: _readable(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_readable(item) for item in value]
    return value


def _context(ctx: Any, name: str) -> Any:
    if name == "ctx":
        return ctx
    value = getattr(ctx, name)
    # LangSmith passes `Run` and `Example` objects to local evaluators, dicts to uploaded ones.
    return _readable(value.model_dump() if hasattr(value, "model_dump") else value)


class _Node:
    _outputs: Optional[set] = None
    _name = "node"
    _run_type = "chain"

    def __getattr__(self, name: str) -> _Ref:
        if name.startswith("_"):
            raise AttributeError(name)
        return _Ref(self, name)

    def _sources(self):
        return ((name, ref._root) for name, ref in self._inputs.items())

    def _values(self, ctx: Any, results: dict) -> dict:
        return {name: ref._resolve(ctx, results) for name, ref in self._inputs.items()}

    def _traced_run(self, ctx: Any, results: dict) -> Any:
        # Resolve inputs first so the trace shows only what this node reads,
        # not the whole context and every earlier node's outputs.
        values = self._values(ctx, results)
        return traceable(
            name=self._name,
            run_type=self._run_type,
            process_inputs=lambda inputs: inputs["values"],
        )(self._run)(values)


class _CodeNode(_Node):
    def __init__(self, fn: Callable[..., Any]) -> None:
        self._fn, self._inputs, self._name = fn, {}, fn.__name__
        self._local_ns = _enclosing_locals(fn, _annotation_roots(fn))

    def _resolve_marker(self, annotation: Any) -> _Ref | None:
        marker = _context_marker(annotation)
        if marker is not None or not isinstance(annotation, str):
            return marker
        path = _annotation_path(annotation)
        if not path:
            return None
        root, *attrs = path
        if root in self._local_ns:
            value = self._local_ns[root]
        else:
            fn_globals = getattr(inspect.unwrap(self._fn), "__globals__", None)
            if not fn_globals or root not in fn_globals:
                return None
            value = fn_globals[root]
        for attr in attrs:
            try:
                value = getattr(value, attr)
            except (AttributeError, ImportError):
                return None
        return _context_marker(value)

    def _sources(self):
        for name, param in inspect.signature(self._fn).parameters.items():
            # Parameters with defaults are options; Python fills them in.
            if param.default is not param.empty:
                continue
            marker = self._resolve_marker(param.annotation)
            if marker is not None:
                yield name, marker._root
            elif name in _CONTEXT_NAMES:
                yield name, name
            else:
                # A parameter named after another node reads that node's outputs.
                yield name, self._fn.__globals__.get(name, name)

    def _values(self, ctx: Any, results: dict) -> dict:
        return {
            name: results[src] if isinstance(src, _Node) else _context(ctx, src)
            for name, src in self._sources()
        }

    def _run(self, values: dict) -> Any:
        return self._fn(**values)


def node(fn: Optional[Callable[..., Any]] = None, **_: Any) -> Any:
    return _CodeNode(fn) if fn else _CodeNode


class LLM(_Node):
    _run_type = "llm"

    def __init__(
        self,
        *,
        model: str,
        prompt: Union[str, list[tuple[str, str]]],
        inputs: Optional[dict[str, _Ref]] = None,
        output_schema: Optional[Any] = None,
        feedback_key: str = "score",
        name: str = "LLM",
        **_: Any,
    ) -> None:
        self._model, self._prompt, self._inputs = model, prompt, inputs or {}
        self._output_schema, self._feedback_key = output_schema, feedback_key
        self._name = name
        if output_schema is None:
            self._outputs = {feedback_key}
        elif isinstance(output_schema, dict):
            self._outputs = set(output_schema["properties"])
        else:
            self._outputs = set(output_schema.__annotations__)

    def _messages(self, values: dict) -> list[dict]:
        def fill(text: str) -> str:
            return re.sub(r"\{\{(\w+)\}\}", lambda m: str(values.get(m[1], m[0])), text)

        prompt = self._prompt
        if isinstance(prompt, str):
            prompt = [("user", prompt)]
        return [{"role": role, "content": fill(text)} for role, text in prompt]

    def _run(self, values: dict) -> Any:
        from langchain.chat_models import init_chat_model

        schema = self._output_schema or {
            "title": "result",
            "type": "object",
            "properties": {self._feedback_key: {"type": "number"}},
            "required": [self._feedback_key],
        }
        if isinstance(schema, dict):
            schema = {"title": "result", **schema}
        result = (
            init_chat_model(self._model)
            .with_structured_output(schema)
            .invoke(self._messages(values))
        )
        # A Pydantic schema gives a model instance; TypedDicts and dicts give a dict.
        return result.model_dump() if hasattr(result, "model_dump") else result


def _is_messages(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(m, BaseMessage)
            or (isinstance(m, dict) and ("role" in m or "type" in m))
            for m in value
        )
    )


class DecisionModel(_Node):
    """Asks a decision model typed questions about its inputs.

    `model` is a `BaseDecisionModel`, or a `typesafe:` model name like
    `typesafe:jev-latest`.
    """

    _run_type = "llm"

    def __init__(
        self,
        *,
        model: Union[str, BaseDecisionModel],
        questions: dict[str, Question],
        inputs: Optional[dict[str, _Ref]] = None,
        name: str = "DecisionModel",
        **_: Any,
    ) -> None:
        self._model, self._questions, self._inputs = model, questions, inputs or {}
        self._outputs, self._name = set(questions), name

    def _decision_model(self) -> BaseDecisionModel:
        if isinstance(self._model, BaseDecisionModel):
            return self._model
        provider, _, name = self._model.partition(":")
        if provider != "typesafe":
            raise ValueError(
                f"Unknown decision model {self._model!r}; pass a BaseDecisionModel"
            )
        try:
            from langchain_typesafe import TypeSafeClassifier
        except ImportError as e:
            raise ImportError(
                "typesafe: models need langchain-typesafe; "
                'install it with `pip install "openevals[typesafe]"`'
            ) from e
        return TypeSafeClassifier(model=name)

    def _run(self, values: dict) -> dict:
        only = next(iter(values.values())) if len(values) == 1 else None
        state = only if _is_messages(only) else values
        response = self._decision_model().invoke(
            {"state": state, "questions": self._questions}
        )
        return {key: getattr(a, a.type) for key, a in response.answers.items()}


class Graph:
    def __init__(self, nodes: list[_Node]) -> None:
        # Checked here so a mistake fails before any model is called.
        for step in nodes:
            for name, src in step._sources():
                if src not in nodes and src not in _CONTEXT_NAMES:
                    raise ValueError(f"{name!r} is not a context or a listed node")
            for ref in step._inputs.values():
                keys = ref._root._outputs if isinstance(ref._root, _Node) else None
                if keys is not None and ref._path and ref._path[0] not in keys:
                    raise ValueError(f"No output {ref._path[0]!r} in {sorted(keys)}")
        self.order: list[_Node] = []

        def place(step: _Node, path: tuple = ()) -> None:
            if step in path:
                raise ValueError("Graph([...]) has a cycle")
            if step not in self.order:
                for _, src in step._sources():
                    if isinstance(src, _Node):
                        place(src, (*path, step))
                self.order.append(step)

        for step in nodes:
            place(step)

    def run(self, ctx: Any = None, /, **context: Any) -> dict[_Node, Any]:
        """Runs each node after the nodes it reads; returns each node's outputs.

        Pass the context as keywords, like `graph.run(run=run, example=example)`,
        or as one object with those attributes.
        """
        if ctx is None:
            ctx = SimpleNamespace(**context)
        results: dict[_Node, Any] = {}
        for step in self.order:
            results[step] = step._traced_run(ctx, results)
        return results

    def as_evaluator(
        self, node: _Node, *, key: Optional[str] = None
    ) -> Callable[..., dict[str, Any]]:
        """A LangSmith evaluator that runs the graph and reports `node`'s outputs.

        The feedback is `node`'s `score` (and `comment`, if any), or its only
        output. Without `key`, LangSmith names the feedback: after the
        evaluator in LangSmith, after `node` in local `evaluate()`.
        """
        if node not in self.order:
            raise ValueError("as_evaluator needs a node in this graph")

        def evaluator(run: Any, example: Any = None) -> dict[str, Any]:
            outputs = self.run(run=run, example=example)[node]
            if "score" in outputs:
                score = outputs["score"]
            elif len(outputs) == 1:
                [score] = outputs.values()
            else:
                raise ValueError(
                    f"{node._name!r} returns {sorted(outputs)}; "
                    "return a 'score' to use it as the evaluator's result"
                )
            result = {"score": score}
            if "comment" in outputs:
                result["comment"] = outputs["comment"]
            if key is not None:
                result["key"] = key
            return result

        evaluator.__name__ = node._name
        return evaluator
