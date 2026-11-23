"""Metrics for correction outputs and edit decisions."""

from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence


def _prf(tp: int, fp: int, fn: int, beta: float = 0.5) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    beta2 = beta * beta
    fbeta = ((1 + beta2) * precision * recall / (beta2 * precision + recall)
             if beta2 * precision + recall else 0.0)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f0_5": fbeta}


def edit_tag_metrics(
    gold: Sequence[Sequence[str]],
    predicted: Sequence[Sequence[str]],
    *,
    keep_label: str = "$KEEP",
) -> dict[str, float | int]:
    """Compute binary edit-detection (GED) precision/recall/F0.5.

    The actual correction label is intentionally ignored here: replacing a
    token with the wrong edit still counts as detecting an error.
    """
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted batch sizes differ")
    tp = fp = fn = 0
    for gold_row, predicted_row in zip(gold, predicted):
        if len(gold_row) != len(predicted_row):
            raise ValueError("gold and predicted token counts differ")
        for gold_label, predicted_label in zip(gold_row, predicted_row):
            gold_edit = gold_label != keep_label
            pred_edit = predicted_label != keep_label
            tp += int(gold_edit and pred_edit)
            fp += int(not gold_edit and pred_edit)
            fn += int(gold_edit and not pred_edit)
    return _prf(tp, fp, fn)


def correction_tag_metrics(
    gold: Sequence[Sequence[str]],
    predicted: Sequence[Sequence[str]],
    *,
    keep_label: str = "$KEEP",
) -> dict[str, float | int]:
    """Compute exact-label GEC edit precision/recall/F0.5.

    A wrong edit label is both a false positive for the emitted operation and
    a false negative for the required operation. KEEP/KEEP positions affect
    exact-label accuracy but do not inflate edit precision or recall.
    """
    if len(gold) != len(predicted):
        raise ValueError("gold and prediction batch sizes differ")
    tp = fp = fn = exact = supervised = 0
    for gold_row, predicted_row in zip(gold, predicted):
        if len(gold_row) != len(predicted_row):
            raise ValueError("gold and predicted token counts differ")
        for expected, actual in zip(gold_row, predicted_row):
            supervised += 1
            exact += int(expected == actual)
            if actual != keep_label and actual == expected:
                tp += 1
            elif actual != keep_label:
                fp += 1
            if expected != keep_label and actual != expected:
                fn += 1
    result = _prf(tp, fp, fn)
    result["exact_label_accuracy"] = exact / supervised if supervised else 0.0
    result["supervised_token_count"] = supervised
    return result


def correction_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
    *,
    is_identity: Sequence[bool] | None = None,
) -> dict[str, float | int]:
    if len(references) != len(predictions):
        raise ValueError("reference and prediction counts differ")
    exact = sum(reference == prediction for reference, prediction in zip(references, predictions))
    result: dict[str, float | int | None] = {
        "sentence_exact_match": exact / len(references) if references else 0.0,
        "sentence_count": len(references),
    }
    if is_identity is not None:
        if len(is_identity) != len(predictions):
            raise ValueError("identity flags and predictions differ in length")
        identity = [prediction for prediction, flag in zip(predictions, is_identity) if flag]
        identity_refs = [reference for reference, flag in zip(references, is_identity) if flag]
        preserved = sum(reference == prediction for reference, prediction in zip(identity_refs, identity))
        result["identity_preservation_rate"] = preserved / len(identity) if identity else None
        result["identity_false_edit_rate"] = (
            1.0 - result["identity_preservation_rate"] if identity else None
        )
        result["identity_sentence_count"] = len(identity)
    return result


def final_output_edit_metrics(
    sources: Sequence[str], references: Sequence[str], predictions: Sequence[str]
) -> dict[str, float | int]:
    """Score final text edits as exact source-relative token edit multisets.

    Deterministic minimum-edit alignment yields token-level substitutions,
    deletions, and insertions. Atomic edits let a partly-correct multi-token
    correction receive credit even when the remaining adjacent tokens differ.
    """
    if not (len(sources) == len(references) == len(predictions)):
        raise ValueError("source, reference, and prediction counts differ")
    gold_edits: Counter[tuple[int, int, str, str, str, int]] = Counter()
    predicted_edits: Counter[tuple[int, int, str, str, str, int]] = Counter()
    for index, (source, reference, prediction) in enumerate(zip(sources, references, predictions)):
        gold, predicted = _final_output_edit_sets(source, reference), _final_output_edit_sets(source, prediction)
        gold_edits.update({(index, *key): count for key, count in gold.items()})
        predicted_edits.update({(index, *key): count for key, count in predicted.items()})
    tp = sum((gold_edits & predicted_edits).values())
    fp = sum((predicted_edits - gold_edits).values())
    fn = sum((gold_edits - predicted_edits).values())
    result = _prf(tp, fp, fn)
    result["gold_edit_count"] = sum(gold_edits.values())
    result["predicted_edit_count"] = sum(predicted_edits.values())
    return result


def _final_output_edit_sets(source: str, target: str) -> Counter[tuple[int, str, str, str, int]]:
    """Extract deterministic source-relative edit multisets for one sentence.

    This is shared by corpus-wide scoring and the per-GEG-tag/family views so
    grouped and aggregate scores use precisely the same operational edits.
    """
    from filly_gec.tagging.tokenizer import tokenize_text

    source_tokens = tokenize_text(source)
    target_tokens = tokenize_text(target)
    n, m = len(source_tokens), len(target_tokens)
    distance = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        distance[i][0] = i
    for j in range(m + 1):
        distance[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            substitution = distance[i - 1][j - 1] + int(
                source_tokens[i - 1] != target_tokens[j - 1]
            )
            distance[i][j] = min(
                substitution, distance[i - 1][j] + 1, distance[i][j - 1] + 1
            )
    i, j = n, m
    reverse_edits: list[tuple[int, str, str, str]] = []
    while i or j:
        if (i and j and source_tokens[i - 1] == target_tokens[j - 1]
                and distance[i][j] == distance[i - 1][j - 1]):
            i -= 1
            j -= 1
        elif i and j and distance[i][j] == distance[i - 1][j - 1] + 1:
            reverse_edits.append((i - 1, "replace", source_tokens[i - 1], target_tokens[j - 1]))
            i -= 1
            j -= 1
        elif i and distance[i][j] == distance[i - 1][j] + 1:
            reverse_edits.append((i - 1, "delete", source_tokens[i - 1], ""))
            i -= 1
        else:
            reverse_edits.append((i, "insert", "", target_tokens[j - 1]))
            j -= 1
    result: Counter[tuple[int, str, str, str, int]] = Counter()
    insertion_ordinals: Counter[int] = Counter()
    for source_position, operation, before, after in reversed(reverse_edits):
        ordinal = insertion_ordinals[source_position] if operation == "insert" else 0
        if operation == "insert":
            insertion_ordinals[source_position] += 1
        result[(source_position, operation, before, after, ordinal)] += 1
    return result


def final_output_edit_counts(source: str, reference: str, prediction: str) -> dict[str, int]:
    """Return exact source→gold vs source→prediction edit-set counts for one row."""
    gold = _final_output_edit_sets(source, reference)
    predicted = _final_output_edit_sets(source, prediction)
    return {
        "tp": sum((gold & predicted).values()),
        "fp": sum((predicted - gold).values()),
        "fn": sum((gold - predicted).values()),
        "gold_edit_count": sum(gold.values()),
        "predicted_edit_count": sum(predicted.values()),
    }


def confusion_matrix_binary(
    gold: Sequence[bool], predicted: Sequence[bool]
) -> dict[str, int]:
    if len(gold) != len(predicted):
        raise ValueError("binary gold and predicted lengths differ")
    return {
        "true_positive": sum(g and p for g, p in zip(gold, predicted)),
        "false_positive": sum((not g) and p for g, p in zip(gold, predicted)),
        "false_negative": sum(g and (not p) for g, p in zip(gold, predicted)),
        "true_negative": sum((not g) and (not p) for g, p in zip(gold, predicted)),
    }
