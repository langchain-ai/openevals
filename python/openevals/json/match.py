from typing import Literal, Optional, Dict, Any, Union
from openevals.types import (
    EvaluatorResult,
    SimpleEvaluator,
    SimpleAsyncEvaluator,
)
from openevals.utils import _run_evaluator, _arun_evaluator
from openevals.llm import (
    _create_llm_as_judge_scorer,
    _create_async_llm_as_judge_scorer,
    ModelClient,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langsmith import get_current_run_tree

# Sentinel field name used to represent a list item that has no keys of its
# own (an empty dict, e.g. `{}`). Matching and unmatched-item tracking below
# is keyed on field presence, so a record with zero fields would otherwise be
# invisible to scoring whether or not it was actually matched. This marker
# guarantees such a record still contributes a scored key.
_EMPTY_RECORD_KEY = "__openevals_empty_record"


SYSTEM_PROMPT = """You are an LLM that evaluates the accuracy of structured outputs.
Make sure to evaluate each key the users ask you to evaluate separately. Assign the score
for each key based on its own criteria - DO NOT convolute the scores of different keys.
Also only evaluate the output vs. the reference output based on the criteria. DO NOT EVALUATE
BASED ON ANYTHING ELSE. If the output does not match the reference output in some way that
is not mentioned in the criteria that is not a problem and you should ignore those discrepancies.
Only focus on finding discrepancies based on the criteria. If there is a None value being compared
to a non-None value, you should assign a score of 0.
"""

USER_PROMPT = """Please evaluate the accuracy of the following output keys according to these criteria:
{rubric}
<Outputs>
{outputs}
</Outputs>
<Expected Outputs>
{reference_outputs}
</Expected Outputs>"""


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without treating booleans as numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def _validate_parameters(
    *,
    judge: Optional[Union[ModelClient, BaseChatModel]],
    model: Optional[str],
    rubric: Dict[str, str],
) -> None:
    """Validate that judge/model and rubric parameters are consistent.

    Args:
        judge: The judge model client
        model: The model name string
        rubric: The rubric dictionary

    Raises:
        ValueError: If the combination of parameters is invalid
    """
    if not judge and not model and len(rubric) != 0:
        raise ValueError("When passing rubric, either judge or model must be provided")
    if len(rubric) == 0 and (judge or model):
        raise ValueError(
            "A judge model is only used and may only be provided when also passing a rubric for grading specific keys."
        )


def _prepare_parameters(
    *,
    outputs: Any,
    reference_outputs: Any,
    rubric: Dict[str, str],
    exclude_keys: list[str],
    use_reasoning: bool,
    list_match_mode: Literal[
        "superset", "subset", "same_elements", "ordered"
    ] = "same_elements",
):
    json_schema: dict = {
        "type": "object",
        "title": "structured_match_score",
        "description": "Scores measuring the accuracy of structured outputs",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }

    scores = {}
    formatted_rubric = ""
    use_list_reducer = False

    if isinstance(outputs, list):
        use_list_reducer = True
        if not isinstance(reference_outputs, list):
            raise ValueError(
                "If outputs is a list, reference_outputs must also be a list"
            )

        # Create mapping dictionaries
        outputs_to_use = {}
        reference_outputs_to_use = {}

        if list_match_mode == "ordered":
            # Outputs/Reference outputs must be in the same order
            for i in range(len(outputs)):
                for key, value in outputs[i].items():
                    outputs_to_use[f"{key}_{i}"] = value
                if not outputs[i] and i >= len(reference_outputs):
                    # An extra empty item has no fields to score.
                    outputs_to_use[f"{_EMPTY_RECORD_KEY}_{i}"] = outputs[i]
            for i in range(len(reference_outputs)):
                for key, value in reference_outputs[i].items():
                    reference_outputs_to_use[f"{key}_{i}"] = value
                if not reference_outputs[i] and i >= len(outputs):
                    # An extra empty reference item has no fields to score.
                    reference_outputs_to_use[f"{_EMPTY_RECORD_KEY}_{i}"] = (
                        reference_outputs[i]
                    )

        elif list_match_mode == "superset":
            # Match each reference output to the best matching output
            available_outputs = list(range(len(outputs)))
            matched_references = set()

            for i, ref_item in enumerate(reference_outputs):
                best_match_idx = None
                best_match_score = -1

                # Try each available output item
                for out_idx in available_outputs:
                    output_item = outputs[out_idx]

                    # Calculate match score based on exact matches of keys
                    match_score = 0
                    for key in ref_item:
                        if (
                            key in output_item
                            and key not in exclude_keys
                            and key not in rubric
                        ):
                            match_score += int(
                                _json_equal(ref_item[key], output_item[key])
                            )

                    # If this is the best match so far, update
                    if match_score > best_match_score:
                        best_match_score = match_score
                        best_match_idx = out_idx

                # If we found a match, use it
                if best_match_idx is not None:
                    for key, value in outputs[best_match_idx].items():
                        outputs_to_use[f"{key}_{i}"] = value

                    for key, value in ref_item.items():
                        reference_outputs_to_use[f"{key}_{i}"] = value

                    # Remove the used output from available options
                    available_outputs.remove(best_match_idx)
                    matched_references.add(i)
                else:
                    # There were extra reference items
                    if ref_item:
                        for key, value in ref_item.items():
                            reference_outputs_to_use[f"{key}_{i}"] = value
                    else:
                        # An extra item with no fields would otherwise leave
                        # no trace in reference_outputs_to_use and be dropped.
                        reference_outputs_to_use[f"{_EMPTY_RECORD_KEY}_{i}"] = ref_item

        else:  # "same_items" or "subset"
            # Match each output to the best matching reference
            available_references = list(range(len(reference_outputs)))
            matched_outputs = set()

            exact_matches: Dict[int, int] = {}
            if list_match_mode == "same_elements":
                # Detect a full multiset match before applying the score-based
                # greedy matching below. This keeps reordered records from
                # consuming a partial match that leaves another exact pair
                # impossible to form without changing partial-match scoring.
                candidate_matches: Dict[int, int] = {}
                candidate_references = list(available_references)
                for i, output_item in enumerate(outputs):
                    output_item_for_match = {
                        key: value
                        for key, value in output_item.items()
                        if key not in exclude_keys and key not in rubric
                    }
                    for ref_idx in candidate_references:
                        reference_item_for_match = {
                            key: value
                            for key, value in reference_outputs[ref_idx].items()
                            if key not in exclude_keys and key not in rubric
                        }
                        if _json_equal(output_item_for_match, reference_item_for_match):
                            candidate_matches[i] = ref_idx
                            candidate_references.remove(ref_idx)
                            break
                if len(candidate_matches) == len(outputs) and len(outputs) == len(
                    reference_outputs
                ):
                    exact_matches = candidate_matches
                    available_references = candidate_references

            for i, output_item in enumerate(outputs):
                if i in exact_matches:
                    best_match_idx = exact_matches[i]
                else:
                    best_match_idx = None
                    best_match_score = -1

                    # Try each available reference item
                    for ref_idx in available_references:
                        ref_item = reference_outputs[ref_idx]

                        # Calculate match score based on exact matches of keys
                        match_score = 0
                        for key in output_item:
                            if (
                                key in ref_item
                                and key not in exclude_keys
                                and key not in rubric
                            ):
                                match_score += int(
                                    _json_equal(output_item[key], ref_item[key])
                                )

                        # If this is the best match so far, update
                        if match_score > best_match_score:
                            best_match_score = match_score
                            best_match_idx = ref_idx

                # If we found a match, use it
                if best_match_idx is not None:
                    for key, value in output_item.items():
                        outputs_to_use[f"{key}_{i}"] = value

                    for key, value in reference_outputs[best_match_idx].items():
                        reference_outputs_to_use[f"{key}_{i}"] = value

                    if i not in exact_matches:
                        # Remove the used reference from available options
                        available_references.remove(best_match_idx)
                    matched_outputs.add(i)
                else:
                    # There were extra output items
                    if output_item:
                        for key, value in output_item.items():
                            outputs_to_use[f"{key}_{i}"] = value
                    else:
                        # An extra item with no fields would otherwise leave
                        # no trace in outputs_to_use and be silently dropped.
                        outputs_to_use[f"{_EMPTY_RECORD_KEY}_{i}"] = output_item

            # For "same_elements" mode: penalize unmatched references
            if list_match_mode == "same_elements":
                for ref_idx in available_references:
                    ref_item = reference_outputs[ref_idx]
                    dummy_idx = len(outputs) + available_references.index(ref_idx)
                    if ref_item:
                        for key, value in ref_item.items():
                            reference_outputs_to_use[f"{key}_{dummy_idx}"] = value
                    else:
                        # Same as above, mirrored for an unmatched reference item.
                        reference_outputs_to_use[f"{_EMPTY_RECORD_KEY}_{dummy_idx}"] = (
                            ref_item
                        )

        outputs = outputs_to_use
        reference_outputs = reference_outputs_to_use

    for raw_key, value in outputs.items():
        if use_list_reducer:
            key = raw_key[: raw_key.rfind("_")]
        else:
            key = raw_key
        if key in exclude_keys:
            continue
        if raw_key not in reference_outputs:
            scores[raw_key] = 0
            continue
        if key not in rubric and _json_equal(reference_outputs[raw_key], value):
            scores[raw_key] = 1
        elif key not in rubric:
            scores[raw_key] = 0
        else:
            key_criteria = rubric[key]
            formatted_rubric += f"Key: {key}, Criteria: {key_criteria}\n"
            if not use_reasoning:
                json_schema["properties"][raw_key] = {
                    "type": "boolean",
                    "description": f"Does the output for key {key}, follow the criteria? {key_criteria}",
                }
            else:
                json_schema["properties"][raw_key] = {
                    "type": "object",
                    "properties": {
                        "reasoning": {
                            "type": "string",
                            "description": f"Reasoning for the score you assigned to key {key}",
                        },
                        "score": {
                            "type": "boolean",
                            "description": f"Does the output for key {key}, follow the criteria? {key_criteria}",
                        },
                    },
                    "required": ["score", "reasoning"],
                    "additionalProperties": False,
                }

    for raw_key, value in reference_outputs.items():
        if use_list_reducer:
            key = raw_key[: raw_key.rfind("_")]
        else:
            key = raw_key
        if key not in exclude_keys and raw_key not in outputs:
            scores[raw_key] = 0

    return (
        outputs,
        reference_outputs,
        json_schema,
        scores,
        formatted_rubric,
        use_list_reducer,
    )


def _aggregate_results(
    *,
    score_key: str,
    scores: dict,
    use_list_reducer: bool,
    aggregator: Optional[Literal["average", "all"]],
    list_aggregator: Literal["average", "all"],
) -> dict:
    if use_list_reducer:
        # First group scores by index
        index_grouped_scores: dict = {}
        for k, v in scores.items():
            index = k[k.rfind("_") + 1 :]
            if index not in index_grouped_scores:
                index_grouped_scores[index] = {}
            base_key = k[: k.rfind("_")]
            index_grouped_scores[index][base_key] = v

        # Apply aggregator to each index group first
        if aggregator == "average":
            index_scores = {}
            for index, group in index_grouped_scores.items():
                if group:  # Skip empty groups
                    total = sum(
                        float(v["score"]) if isinstance(v, dict) else float(v)
                        for v in group.values()
                    )
                    index_scores[index] = total / len(group)
        elif aggregator == "all":
            index_scores = {}
            for index, group in index_grouped_scores.items():
                if group:  # Skip empty groups
                    has_non_one = any(
                        (float(v["score"]) if isinstance(v, dict) else float(v)) != 1
                        for v in group.values()
                    )
                    index_scores[index] = 0 if has_non_one else 1
        else:
            # If no aggregator, keep original structure but grouped by index
            index_scores = index_grouped_scores

        # Then apply list_aggregator across indices
        if list_aggregator == "average":
            if all(isinstance(v, (int, float)) for v in index_scores.values()):
                score = (
                    sum(index_scores.values()) / len(index_scores)
                    if index_scores
                    else 0
                )
                return {f"{score_key}:{aggregator}": score}
            else:
                # For complex structures, do deeper aggregation
                scores_aggregated_across_list: dict = {}
                for _, group in index_scores.items():
                    for key, value in group.items():
                        if key not in scores_aggregated_across_list:
                            scores_aggregated_across_list[key] = []
                        scores_aggregated_across_list[key].append(value)

                # Average across indices for each key
                result = {}
                for key, values in scores_aggregated_across_list.items():
                    if values:
                        result[f"{score_key}:{key}"] = sum(
                            [
                                (float(v["score"]) if isinstance(v, dict) else float(v))
                                for v in values
                            ]
                        ) / len(values)

                return result
        elif list_aggregator == "all":
            if all(isinstance(v, (int, float)) for v in index_scores.values()):
                score = 0 if any(v != 1 for v in index_scores.values()) else 1
                return {f"{score_key}:{aggregator}": score}
            else:
                # For complex structures, do deeper aggregation
                scores_aggregated_across_list = {}
                for _, group in index_scores.items():
                    for key, value in group.items():
                        if key not in scores_aggregated_across_list:
                            scores_aggregated_across_list[key] = []
                        scores_aggregated_across_list[key].append(value)

                # Apply 'all' aggregation across indices for each key
                result = {}
                for key, values in scores_aggregated_across_list.items():
                    result[f"{score_key}:{key}"] = (
                        0
                        if any(
                            (float(v["score"]) if isinstance(v, dict) else float(v))
                            != 1
                            for v in values
                        )
                        else 1
                    )

                return result

    # Handle non-list case or fallback
    if aggregator == "average":
        score = (
            sum(
                float(v["score"]) if isinstance(v, dict) else float(v)
                for v in scores.values()
            )
            / len(scores)
            if scores
            else 0
        )
        return {f"{score_key}:{aggregator}": score}
    elif aggregator == "all":
        score = (
            0
            if any(
                (float(v["score"]) if isinstance(v, dict) else float(v)) != 1
                for v in scores.values()
            )
            else 1
        )
        return {f"{score_key}:{aggregator}": score}
    else:
        # No aggregator, return scores as-is
        results = {}
        for key, value in scores.items():
            results[f"{score_key}:{key}"] = value
        return results


def create_json_match_evaluator(
    *,
    aggregator: Optional[Literal["average", "all"]] = None,
    list_aggregator: Literal["average", "all"] = "all",
    rubric: Dict[str, str] = {},
    exclude_keys: list[str] = [],
    judge: Optional[
        Union[
            ModelClient,
            BaseChatModel,
        ]
    ] = None,
    model: Optional[str] = None,
    use_reasoning: bool = True,
    list_match_mode: Literal[
        "superset", "subset", "same_elements", "ordered"
    ] = "same_elements",
) -> SimpleEvaluator:
    """
    Create an evaluator to evaluate the accuracy of structured outputs.

    Parameters:
        aggregator (Optional[Literal["average", "all"]]): The aggregation method to use for combining the keys of each structured object.
            Defaults to None. If None, will return a single EvaluatorResult for each key that appears in either
            the outputs or the reference_outputs or both. If "average", will return a single EvaluatorResult that
            is the average of the feedback for each key in the outputs/reference_outputs. If "all", will return
            a single EvaluatorResult that is a combined and statement of the feedback for each key in the outputs/reference_outputs.
            If "all"/"average" the feedback key returned will be called "json_match"
        list_aggregator (Literal["average", "all"]): The aggregation method to use when evaluating a list of outputs.
            Defaults to "all". If "all", the score for a single feedback key will be a combined and statement of the scores for
            that key across all elements of the list. If "average", the score for a single feedback key will be the
            average of the scores for that key across all elements of the list
        rubric (Optional[Dict[str,str]]): The rubric to use for the judge. Each entry of the dict is a
            key/value pair where the key is the structured output key and the value is the criteria for the LLM to
            evaluate that key on against the reference output.
        exclude_keys (Optional[list[str]]): The keys to exclude from the evaluation. Use this if there are
            keys in your structured output you don't care about evaluating. Every key not in `exclude_keys` or in `rubric`
            will be evaluated for exact match with the reference output.
        judge (ModelClient or BaseChatModel): The judge to use for the evaluation.
        model (str): The model to use for the evaluation.
        use_reasoning (bool): Whether to use reasoning for the keys in `rubric`. Defaults to True.
        list_match_mode (Literal["superset", "subset", "same_elements", "ordered"]): The mode to use for matching list elements.
            Defaults to "same_elements". If "same_elements", matches every element of outputs with reference_outputs and vice versa.
            If "subset", matches elements of outputs with reference_outputs. If "superset", matches elements of reference_outputs
            with outputs. If "ordered", matches elements by their index position.

    Returns:
        A function that takes in outputs and reference_outputs and returns an EvaluatorResult or list of EvaluatorResults.
    """
    _validate_parameters(judge=judge, model=model, rubric=rubric)

    def wrapped_evaluator(
        *,
        outputs: Any,
        reference_outputs: Any,
        **kwargs,
    ) -> list[EvaluatorResult]:
        (
            outputs_prepared,
            reference_outputs_prepared,
            json_schema,
            scores,
            formatted_rubric,
            use_list_reducer,
        ) = _prepare_parameters(
            outputs=outputs,
            reference_outputs=reference_outputs,
            rubric=rubric,
            exclude_keys=exclude_keys,
            use_reasoning=use_reasoning,
            list_match_mode=list_match_mode,
        )

        # Identify which keys need LLM evaluation
        llm_keys = (
            set(json_schema["properties"].keys())
            if len(formatted_rubric) > 0
            else set()
        )

        # Special handling when aggregator is specified - aggregate all keys at once
        if aggregator is not None:
            # Create a single scorer that handles all keys
            def _aggregate_scorer(**kwargs_inner) -> Union[dict, float, tuple]:
                # Get LLM scores if needed
                if llm_keys:
                    key_scorer = _create_llm_as_judge_scorer(
                        system=SYSTEM_PROMPT,
                        prompt=USER_PROMPT,
                        schema=json_schema,
                        judge=judge,
                        model=model,
                    )

                    # Format outputs
                    output_strs = [
                        f"{rk}: {outputs_prepared[rk]}"
                        for rk in llm_keys
                        if rk in outputs_prepared
                    ]
                    expected_strs = [
                        f"{rk}: {reference_outputs_prepared[rk]}"
                        for rk in llm_keys
                        if rk in reference_outputs_prepared
                    ]

                    # Call LLM
                    llm_scores = key_scorer(
                        outputs="\n".join(output_strs),
                        reference_outputs="\n".join(expected_strs),
                        rubric=formatted_rubric,
                    )
                else:
                    llm_scores = {}

                # Combine all scores
                all_scores = {**scores, **llm_scores}

                # Aggregate
                aggregated = _aggregate_results(
                    score_key="json_match",
                    scores=all_scores,
                    use_list_reducer=use_list_reducer,
                    aggregator=aggregator,
                    list_aggregator=list_aggregator,
                )
                return aggregated

            return _run_evaluator(
                run_name="json_match_evaluator",
                scorer=_aggregate_scorer,
                feedback_key="json_match",
                inputs=outputs,
                reference_outputs=reference_outputs,
                **kwargs,
            )  # type: ignore

        # Group raw keys by their base key for processing
        raw_keys_by_base = {}
        all_raw_keys = set(scores.keys()) | llm_keys
        for raw_key in all_raw_keys:
            base_key = (
                raw_key[: raw_key.rfind("_")]
                if use_list_reducer and "_" in raw_key and raw_key.rfind("_") > 0
                else raw_key
            )
            if base_key not in raw_keys_by_base:
                raw_keys_by_base[base_key] = []
            raw_keys_by_base[base_key].append(raw_key)

        # Process each base key
        all_results = []
        for base_key in sorted(raw_keys_by_base.keys()):
            raw_keys = raw_keys_by_base[base_key]
            needs_llm = any(rk in llm_keys for rk in raw_keys)

            if needs_llm:
                # Create scorer that calls LLM for these keys
                def _scorer(
                    *, base_key=base_key, raw_keys=raw_keys, **kwargs_inner
                ) -> Union[dict, float, tuple]:
                    # Create schema for just these keys
                    key_schema = {
                        "type": "object",
                        "title": "structured_match_score",
                        "description": "Scores measuring the accuracy of structured outputs",
                        "properties": {
                            rk: json_schema["properties"][rk]
                            for rk in raw_keys
                            if rk in json_schema["properties"]
                        },
                        "required": [
                            rk for rk in raw_keys if rk in json_schema["properties"]
                        ],
                        "additionalProperties": False,
                    }

                    # Create LLM scorer
                    key_scorer = _create_llm_as_judge_scorer(
                        system=SYSTEM_PROMPT,
                        prompt=USER_PROMPT,
                        schema=key_schema,
                        judge=judge,
                        model=model,
                    )

                    # Format outputs
                    output_strs = [
                        f"{rk}: {outputs_prepared[rk]}"
                        for rk in raw_keys
                        if rk in outputs_prepared
                    ]
                    expected_strs = [
                        f"{rk}: {reference_outputs_prepared[rk]}"
                        for rk in raw_keys
                        if rk in reference_outputs_prepared
                    ]

                    key_criteria = rubric.get(base_key, "")
                    formatted_key_rubric = (
                        f"Key: {base_key}, Criteria: {key_criteria}\n"
                        if key_criteria
                        else ""
                    )

                    # Call LLM
                    llm_scores = key_scorer(
                        outputs="\n".join(output_strs),
                        reference_outputs="\n".join(expected_strs),
                        rubric=formatted_key_rubric,
                    )

                    # Combine with non-LLM scores
                    all_key_scores = {
                        **{
                            rk: scores.get(rk, 0)
                            for rk in raw_keys
                            if rk not in llm_keys
                        },
                        **llm_scores,
                    }

                    # Aggregate across list items if needed
                    if use_list_reducer and len(raw_keys) > 1:
                        # Fill in missing indices with 0 scores
                        # Determine total number of list items from all scores
                        all_indices = set()
                        for key in scores.keys():
                            if "_" in key:
                                idx = key[key.rfind("_") + 1 :]
                                try:
                                    all_indices.add(int(idx))
                                except ValueError:
                                    pass

                        # Add 0 scores for missing indices
                        for idx in all_indices:
                            expected_key = f"{base_key}_{idx}"
                            if expected_key not in all_key_scores:
                                all_key_scores[expected_key] = 0

                        aggregated = _aggregate_results(
                            score_key="json_match",
                            scores=all_key_scores,
                            use_list_reducer=True,
                            aggregator=None,
                            list_aggregator=list_aggregator,
                        )
                        return aggregated
                    else:
                        # Single key - return with json_match prefix
                        scorer_result = list(all_key_scores.values())[0]
                        if isinstance(scorer_result, dict):
                            try:
                                rt = get_current_run_tree()
                                if rt is not None:
                                    scorer_result["source_run_id"] = rt.id
                            except Exception:
                                pass
                        return {f"json_match:{base_key}": scorer_result}
            else:
                # Non-LLM keys - just aggregate existing scores
                def _scorer(
                    *, raw_keys=raw_keys, **kwargs_inner
                ) -> Union[dict, float, tuple]:
                    key_scores = {rk: scores[rk] for rk in raw_keys}

                    # Aggregate across list items if needed
                    if use_list_reducer and len(raw_keys) > 1:
                        # Fill in missing indices with 0 scores
                        all_indices = set()
                        for key in scores.keys():
                            if "_" in key:
                                idx = key[key.rfind("_") + 1 :]
                                try:
                                    all_indices.add(int(idx))
                                except ValueError:
                                    pass

                        # Add 0 scores for missing indices
                        for idx in all_indices:
                            expected_key = f"{base_key}_{idx}"
                            if expected_key not in key_scores:
                                key_scores[expected_key] = 0

                        aggregated = _aggregate_results(
                            score_key="json_match",
                            scores=key_scores,
                            use_list_reducer=True,
                            aggregator=None,
                            list_aggregator=list_aggregator,
                        )
                        return aggregated
                    else:
                        try:
                            rt = get_current_run_tree()
                            source_run_id = None
                            if rt is not None:
                                source_run_id = rt.id
                        except Exception:
                            pass
                        # Single key - return with json_match prefix
                        return {
                            f"json_match:{base_key}": {
                                "score": key_scores[raw_keys[0]],
                                "source_run_id": source_run_id,
                            }
                        }

            # Extract the original key name for inputs/reference_outputs
            original_key = base_key

            results = _run_evaluator(
                run_name="json_match_evaluator",
                scorer=_scorer,
                feedback_key=f"json_match:{base_key}",
                inputs=outputs_prepared.get(original_key, outputs)
                if original_key
                else outputs,
                reference_outputs=reference_outputs_prepared.get(
                    original_key, reference_outputs
                )
                if original_key
                else reference_outputs,
                **kwargs,
            )
            if isinstance(results, list):
                all_results.extend(results)
            else:
                all_results.append(results)

        return all_results  # type: ignore

    return wrapped_evaluator  # type: ignore


def create_async_json_match_evaluator(
    *,
    aggregator: Optional[Literal["average", "all"]] = None,
    list_aggregator: Literal["average", "all"] = "all",
    rubric: Dict[str, str] = {},
    exclude_keys: list[str] = [],
    judge: Optional[
        Union[
            ModelClient,
            BaseChatModel,
        ]
    ] = None,
    model: Optional[str] = None,
    use_reasoning: bool = True,
    list_match_mode: Literal[
        "superset", "subset", "same_elements", "ordered"
    ] = "same_elements",
) -> SimpleAsyncEvaluator:
    """
    Create an evaluator to evaluate the accuracy of structured outputs.

    Parameters:
        aggregator (Optional[Literal["average", "all"]]): The aggregation method to use for combining the keys of each structured object.
            Defaults to None. If None, will return a single EvaluatorResult for each key that appears in either
            the outputs or the reference_outputs or both. If "average", will return a single EvaluatorResult that
            is the average of the feedback for each key in the outputs/reference_outputs. If "all", will return
            a single EvaluatorResult that is a combined and statement of the feedback for each key in the outputs/reference_outputs.
            If "all"/"average" the feedback key returned will be called "structured_match_score
        list_aggregator (Literal["average", "all"]): The aggregation method to use when evaluating a list of outputs.
            Defaults to "all". If "all", the score for a single feedback key will be a combined and statement of the scores for
            that key across all elements of the list. If "average", the score for a single feedback key will be the
            average of the scores for that key across all elements of the list
        rubric (Optional[Dict[str,str]]): The rubric to use for the judge. Each entry of the dict is a
            key/value pair where the key is the structured output key and the value is the criteria for the LLM to
            evaluate that key on against the reference output.
        exclude_keys (Optional[list[str]]): The keys to exclude from the evaluation. Use this if there are
            keys in your structured output you don't care about evaluating. Every key not in `exclude_keys` or in `rubric`
            will be evaluated for exact match with the reference output.
        judge (ModelClient or BaseChatModel): The judge to use for the evaluation.
        model (str): The model to use for the evaluation.
        use_reasoning (bool): Whether to use reasoning for the keys in `rubric`. Defaults to True.
        list_match_mode (Literal["superset", "subset", "same_elements", "ordered"]): The mode to use for matching list elements.
            Defaults to "same_elements". If "same_elements", matches every element of outputs with reference_outputs and vice versa.
            If "subset", matches elements of outputs with reference_outputs. If "superset", matches elements of reference_outputs
            with outputs. If "ordered", matches elements by their index position.

    Returns:
        A function that takes in outputs and reference_outputs and returns an EvaluatorResult or list of EvaluatorResults.
    """
    _validate_parameters(judge=judge, model=model, rubric=rubric)

    async def wrapped_evaluator(
        *,
        outputs: Any,
        reference_outputs: Any,
        **kwargs,
    ) -> Union[EvaluatorResult, list[EvaluatorResult]]:
        (
            outputs_prepared,
            reference_outputs_prepared,
            json_schema,
            scores,
            formatted_rubric,
            use_list_reducer,
        ) = _prepare_parameters(
            outputs=outputs,
            reference_outputs=reference_outputs,
            rubric=rubric,
            exclude_keys=exclude_keys,
            use_reasoning=use_reasoning,
            list_match_mode=list_match_mode,
        )

        # Identify which keys need LLM evaluation
        llm_keys = (
            set(json_schema["properties"].keys())
            if len(formatted_rubric) > 0
            else set()
        )

        # Special handling when aggregator is specified - aggregate all keys at once
        if aggregator is not None:
            # Create a single scorer that handles all keys
            async def _aggregate_scorer(**kwargs_inner) -> Union[dict, float, tuple]:
                # Get LLM scores if needed
                if llm_keys:
                    key_scorer = _create_async_llm_as_judge_scorer(
                        system=SYSTEM_PROMPT,
                        prompt=USER_PROMPT,
                        schema=json_schema,
                        judge=judge,
                        model=model,
                    )

                    # Format outputs
                    output_strs = [
                        f"{rk}: {outputs_prepared[rk]}"
                        for rk in llm_keys
                        if rk in outputs_prepared
                    ]
                    expected_strs = [
                        f"{rk}: {reference_outputs_prepared[rk]}"
                        for rk in llm_keys
                        if rk in reference_outputs_prepared
                    ]

                    # Call LLM
                    llm_scores = await key_scorer(
                        outputs="\n".join(output_strs),
                        reference_outputs="\n".join(expected_strs),
                        rubric=formatted_rubric,
                    )
                else:
                    llm_scores = {}

                # Combine all scores
                all_scores = {**scores, **llm_scores}

                # Aggregate
                aggregated = _aggregate_results(
                    score_key="json_match",
                    scores=all_scores,
                    use_list_reducer=use_list_reducer,
                    aggregator=aggregator,
                    list_aggregator=list_aggregator,
                )
                return aggregated

            return await _arun_evaluator(
                run_name="json_match_evaluator",
                scorer=_aggregate_scorer,
                feedback_key="json_match",
                inputs=outputs,
                reference_outputs=reference_outputs,
                **kwargs,
            )  # type: ignore

        # Group raw keys by their base key for processing
        raw_keys_by_base = {}
        all_raw_keys = set(scores.keys()) | llm_keys
        for raw_key in all_raw_keys:
            base_key = (
                raw_key[: raw_key.rfind("_")]
                if use_list_reducer and "_" in raw_key and raw_key.rfind("_") > 0
                else raw_key
            )
            if base_key not in raw_keys_by_base:
                raw_keys_by_base[base_key] = []
            raw_keys_by_base[base_key].append(raw_key)

        # Process each base key
        all_results = []
        for base_key in sorted(raw_keys_by_base.keys()):
            raw_keys = raw_keys_by_base[base_key]
            needs_llm = any(rk in llm_keys for rk in raw_keys)

            if needs_llm:
                # Create scorer that calls LLM for these keys
                async def _ascorer(
                    *, base_key=base_key, raw_keys=raw_keys, **kwargs_inner
                ) -> Union[dict, float, tuple]:
                    # Create schema for just these keys
                    key_schema = {
                        "type": "object",
                        "title": "structured_match_score",
                        "description": "Scores measuring the accuracy of structured outputs",
                        "properties": {
                            rk: json_schema["properties"][rk]
                            for rk in raw_keys
                            if rk in json_schema["properties"]
                        },
                        "required": [
                            rk for rk in raw_keys if rk in json_schema["properties"]
                        ],
                        "additionalProperties": False,
                    }

                    # Create LLM scorer
                    key_scorer = _create_async_llm_as_judge_scorer(
                        system=SYSTEM_PROMPT,
                        prompt=USER_PROMPT,
                        schema=key_schema,
                        judge=judge,
                        model=model,
                    )

                    # Format outputs
                    output_strs = [
                        f"{rk}: {outputs_prepared[rk]}"
                        for rk in raw_keys
                        if rk in outputs_prepared
                    ]
                    expected_strs = [
                        f"{rk}: {reference_outputs_prepared[rk]}"
                        for rk in raw_keys
                        if rk in reference_outputs_prepared
                    ]

                    key_criteria = rubric.get(base_key, "")
                    formatted_key_rubric = (
                        f"Key: {base_key}, Criteria: {key_criteria}\n"
                        if key_criteria
                        else ""
                    )

                    # Call LLM
                    scorer_res = key_scorer(
                        outputs="\n".join(output_strs),
                        reference_outputs="\n".join(expected_strs),
                        rubric=formatted_key_rubric,
                    )
                    if hasattr(scorer_res, "__await__"):
                        llm_scores = await scorer_res
                    else:
                        llm_scores = scorer_res

                    # Combine with non-LLM scores
                    all_key_scores = {
                        **{
                            rk: scores.get(rk, 0)
                            for rk in raw_keys
                            if rk not in llm_keys
                        },
                        **llm_scores,
                    }

                    # Aggregate across list items if needed
                    if use_list_reducer and len(raw_keys) > 1:
                        # Fill in missing indices with 0 scores
                        # Determine total number of list items from all scores
                        all_indices = set()
                        for key in scores.keys():
                            if "_" in key:
                                idx = key[key.rfind("_") + 1 :]
                                try:
                                    all_indices.add(int(idx))
                                except ValueError:
                                    pass

                        # Add 0 scores for missing indices
                        for idx in all_indices:
                            expected_key = f"{base_key}_{idx}"
                            if expected_key not in all_key_scores:
                                all_key_scores[expected_key] = 0

                        aggregated = _aggregate_results(
                            score_key="json_match",
                            scores=all_key_scores,
                            use_list_reducer=True,
                            aggregator=None,
                            list_aggregator=list_aggregator,
                        )
                        return aggregated
                    else:
                        # Single key - return with json_match prefix
                        scorer_result = list(all_key_scores.values())[0]
                        if isinstance(scorer_result, dict):
                            try:
                                rt = get_current_run_tree()
                                if rt is not None:
                                    scorer_result["source_run_id"] = rt.id
                            except Exception:
                                pass
                        return {f"json_match:{base_key}": scorer_result}
            else:
                # Non-LLM keys - just aggregate existing scores
                async def _ascorer(
                    *, raw_keys=raw_keys, **kwargs_inner
                ) -> Union[dict, float, tuple]:
                    key_scores = {rk: scores[rk] for rk in raw_keys}

                    # Aggregate across list items if needed
                    if use_list_reducer and len(raw_keys) > 1:
                        aggregated = _aggregate_results(
                            score_key="json_match",
                            scores=key_scores,
                            use_list_reducer=True,
                            aggregator=None,
                            list_aggregator=list_aggregator,
                        )
                        return aggregated
                    else:
                        try:
                            rt = get_current_run_tree()
                            source_run_id = None
                            if rt is not None:
                                source_run_id = rt.id
                        except Exception:
                            pass
                        # Single key - return with json_match prefix
                        return {
                            f"json_match:{base_key}": {
                                "score": key_scores[raw_keys[0]],
                                "source_run_id": source_run_id,
                            }
                        }

            # Extract the original key name for inputs/reference_outputs
            original_key = base_key

            results = await _arun_evaluator(
                run_name="json_match_evaluator",
                scorer=_ascorer,
                feedback_key=f"json_match:{base_key}",
                inputs=outputs_prepared.get(original_key, outputs)
                if original_key
                else outputs,
                reference_outputs=reference_outputs_prepared.get(
                    original_key, reference_outputs
                )
                if original_key
                else reference_outputs,
                **kwargs,
            )
            if isinstance(results, list):
                all_results.extend(results)
            else:
                all_results.append(results)

        return all_results  # type: ignore

    return wrapped_evaluator  # type: ignore
