"""Regression examples for duplicate-word edit and correction-label scoring."""

from __future__ import annotations

import importlib

import pytest

from app.evaluation.engine import _load_edit_metrics


@pytest.fixture(scope="module")
def scorers():
    final_output_edit_counts, _ = _load_edit_metrics()
    module = importlib.import_module(final_output_edit_counts.__module__)
    return final_output_edit_counts, module.correction_tag_metrics


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [
        ("Bumili siya ng bagong libro.", {"tp": 1, "fp": 0, "fn": 0}),
        ("Bumili siya siya ng bagong libro.", {"tp": 0, "fp": 0, "fn": 1}),
        ("Bumili ng bagong libro.", {"tp": 1, "fp": 1, "fn": 0}),
    ],
)
def test_one_duplicate_is_fixed_missed_or_overdeleted(scorers, prediction, expected):
    score, _ = scorers
    counts = score(
        "Bumili siya siya ng bagong libro.",
        "Bumili siya ng bagong libro.",
        prediction,
    )
    assert {key: counts[key] for key in ("tp", "fp", "fn")} == expected


def test_false_delete_on_clean_identity_is_false_positive(scorers):
    score, _ = scorers
    counts = score(
        "Bumili siya ng bagong libro.",
        "Bumili siya ng bagong libro.",
        "Bumili ng bagong libro.",
    )
    assert (counts["tp"], counts["fp"], counts["fn"]) == (0, 1, 0)


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [
        ("Bumili siya ng libro sa tindahan.", {"tp": 2, "fp": 0, "fn": 0}),
        ("Bumili siya siya ng libro sa sa tindahan.", {"tp": 0, "fp": 0, "fn": 2}),
        ("Bumili siya siya ng libro sa tindahan.", {"tp": 1, "fp": 0, "fn": 1}),
        ("Bumili ng libro sa tindahan.", {"tp": 2, "fp": 1, "fn": 0}),
    ],
)
def test_two_duplicate_sites_are_counted_as_separate_edits(scorers, prediction, expected):
    score, _ = scorers
    counts = score(
        "Bumili siya siya ng libro sa sa tindahan.",
        "Bumili siya ng libro sa tindahan.",
        prediction,
    )
    assert {key: counts[key] for key in ("tp", "fp", "fn")} == expected


def test_run_of_three_identical_words_can_receive_partial_edit_credit(scorers):
    score, _ = scorers
    source = "Bumili siya siya siya ng libro."
    target = "Bumili siya ng libro."

    fixed = score(source, target, target)
    partial = score(source, target, "Bumili siya siya ng libro.")

    assert (fixed["tp"], fixed["fp"], fixed["fn"]) == (2, 0, 0)
    assert (partial["tp"], partial["fp"], partial["fn"]) == (1, 0, 1)


def test_equivalent_duplicate_deletion_has_distinct_label_and_output_views(scorers):
    output_score, label_score = scorers
    source = "Ako ay ay masaya."
    target = "Ako ay masaya."

    # Either identical "ay" can be deleted to produce the target. The label
    # view fixes a gold slot and penalizes deleting the other occurrence.
    labels = label_score(
        [["$KEEP", "$DELETE"]],
        [["$DELETE", "$KEEP"]],
    )
    output = output_score(source, target, target)

    assert (labels["tp"], labels["fp"], labels["fn"]) == (0, 1, 1)
    assert (output["tp"], output["fp"], output["fn"]) == (1, 0, 0)


def test_f05_uses_beta_half_and_summed_tp_fp_fn(scorers):
    _, label_score = scorers
    gold = ["$DELETE"] * 75 + ["$KEEP"] * 2
    predicted = ["$DELETE"] * 67 + ["$KEEP"] * 8 + ["$DELETE"] * 2
    counts = label_score([gold], [predicted])
    precision = 67 / 69
    recall = 67 / 75
    independently_calculated = 1.25 * precision * recall / (0.25 * precision + recall)

    assert (counts["tp"], counts["fp"], counts["fn"]) == (67, 2, 8)
    assert counts["f0_5"] == pytest.approx(independently_calculated)
