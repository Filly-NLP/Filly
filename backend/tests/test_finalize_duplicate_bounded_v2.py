from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts import finalize_duplicate_bounded_v2 as report  # noqa: E402


def test_pass1_case_classification_covers_expected_comparison_patterns() -> None:
    expected = {
        (True, True, True): "all_correct",
        (False, False, False): "all_failed",
        (False, True, True): "v2_preserved_v1_gain",
        (False, True, False): "v2_lost_v1_gain",
        (False, False, True): "v2_new_improvement",
        (True, False, True): "v2_fixed_v1_regression",
        (True, True, False): "v2_regressed_from_both",
        (True, False, False): "parent_only_correct",
    }
    assert {flags: report._classify(*flags) for flags in expected} == expected


def test_gain_retention_and_losses_use_explicit_denominators() -> None:
    rows = [
        {"case_type": "new_duplicate_corruption", "parent_correct": False, "v1_correct": True, "v2_correct": True},
        {"case_type": "new_duplicate_corruption", "parent_correct": False, "v1_correct": True, "v2_correct": False},
        {"case_type": "new_duplicate_corruption", "parent_correct": False, "v1_correct": False, "v2_correct": True},
        {"case_type": "new_duplicate_corruption", "parent_correct": True, "v1_correct": False, "v2_correct": True},
        {"case_type": "new_duplicate_corruption", "parent_correct": True, "v1_correct": True, "v2_correct": True},
        {"case_type": "new_duplicate_corruption", "parent_correct": False, "v1_correct": False, "v2_correct": False},
        {"case_type": "identity_plain", "parent_correct": True, "v1_correct": False, "v2_correct": True},
    ]
    gains = report._gain_sets(rows)
    metrics = report._tradeoff(gains)

    assert metrics["v1_gains_over_parent"] == 2
    assert metrics["v1_gains_retained_by_v2"] == 1
    assert metrics["v1_gains_lost_by_v2"] == 1
    assert metrics["v1_gain_retention_denominator"] == 2
    assert metrics["v1_correct_cases"] == 3
    assert metrics["v1_correct_cases_retained_by_v2"] == 2
    assert metrics["v1_correct_cases_lost_by_v2"] == 1
    assert metrics["new_v2_gains_over_v1_and_parent"] == 1
    assert metrics["v2_fixed_v1_regressions"] == 1


def test_prediction_validation_accepts_benchmark_order_but_rejects_stale_rows() -> None:
    cases = [
        {"case_id": "a", "source_text": "s1", "target_text": "g1"},
        {"case_id": "b", "source_text": "s2", "target_text": "g2"},
    ]
    def prediction(case: dict, checkpoint_sha: str = "x") -> dict:
        return {
            "case_id": case["case_id"], "source_text": case["source_text"],
            "target_text": case["target_text"], "checkpoint_sha256": checkpoint_sha,
            "passes": [{"output_text": "output"}] * 5,
        }

    report._validate_predictions(cases, [prediction(cases[1]), prediction(cases[0])], "x", "V1")
    try:
        report._validate_predictions(cases, [prediction(cases[0]), prediction(cases[0])], "x", "V1")
    except ValueError as exc:
        assert "IDs" in str(exc)
    else:
        raise AssertionError("duplicate IDs must fail validation")


def test_identity_metrics_count_false_deletions_and_substitutions() -> None:
    cases = [
        {"case_id": "repeat", "case_type": "identity_repeat", "source": "salamat salamat po", "gold": "salamat salamat po"},
        {"case_id": "plain", "case_type": "identity_plain", "source": "maayos ang bahay", "gold": "maayos ang bahay"},
    ]
    rows = [dict(case, parent_correct=True, v1_correct=True, v2_correct=True) for case in cases]
    def pred(case: dict, output: str) -> dict:
        return {"case_id": case["case_id"], "passes": [{"output_text": output}] * 5}

    parent = [pred(cases[0], "salamat salamat po"), pred(cases[1], "maayos ang bahay")]
    v1 = [pred(cases[0], "salamat po"), pred(cases[1], "maayos ang bahay")]
    v2 = [pred(cases[0], "salamat salamat po"), pred(cases[1], "maayos ang tahanan")]
    identity = report._identity_summary(rows, (parent, v1, v2))

    assert identity["by_group"]["identity_repeat"]["parent"]["exact_identity_preserved"] == 1
    assert identity["by_group"]["identity_repeat"]["v1"]["false_deletion_operations"] == 1
    assert identity["by_group"]["identity_repeat"]["v1"]["collateral_edit_operations"] == 1
    assert identity["by_group"]["identity_plain"]["v2"]["unnecessary_substitution_operations"] == 1


def test_empty_gain_csv_keeps_checkpoint_hash_columns(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    fields = ["case_id", "parent_checkpoint_sha256", "v1_checkpoint_sha256", "v2_checkpoint_sha256"]
    report._write_csv(path, [], fields)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
    assert header == fields


def test_report_rendering_carries_gate_and_original_seen_inventory_limit() -> None:
    def metric(n: int, exact: int) -> dict:
        return {"n": n, "exact_count": exact, "exact_matches": exact,
                "tp": exact, "fp": 0, "fn": n - exact,
                "precision": 1.0 if exact else 0.0,
                "recall": exact / n if n else 0.0,
                "f0_5": exact / n if n else 0.0}

    groups = {"duplicate_corruptions": metric(100, 40), "duplicate_token_coverage=seen": metric(36, 20),
              "duplicate_token_coverage=unseen": metric(64, 20), "target_class=function": metric(50, 25),
              "target_class=content": metric(50, 15), "stratum=initial_function": metric(15, 5),
              "stratum=initial_content": metric(15, 4), "stratum=interior_function": metric(20, 8),
              "stratum=interior_content": metric(20, 8), "stratum=final_content": metric(15, 5),
              "stratum=punctuation_function": metric(15, 5), "subword_bucket=1": metric(87, 35),
              "subword_bucket=2": metric(8, 4), "subword_bucket=3+": metric(5, 1)}
    facts = {"by_pass": {"1": groups, "5": {**groups, "duplicate_corruptions": metric(100, 31)}}}
    stats = {"n": 20, "exact_identity_preserved": 18, "false_deletion_operations": 2,
             "false_deletion_cases": 2, "collateral_edit_operations": 2,
             "unnecessary_substitution_operations": 0, "unnecessary_insertion_operations": 0}
    identity = {"by_group": {name: {model: stats for model in ("parent", "v1", "v2")}
                             for name in ("all_identity_controls", "identity_repeat", "identity_plain")}}
    row = {"case_id": "example", "case_type": "new_duplicate_corruption", "duplicate_word": "sa",
           "seen_unseen": "unseen", "function_content": "function", "position": "interior",
           "tokenization_group": "one-subword", "classification": "v2_preserved_v1_gain",
           "parent_output": "sa sa bahay", "v1_output": "sa bahay", "v2_output": "sa bahay"}
    summary = {"v2_run_id": "run-v2", "v2_experiment_id": "v2", "suite_rows": 120,
               "positive_count": 100, "identity_count": 20, "evaluator_core_fingerprint_sha256": "core",
               "evaluator_code_fingerprint_sha256": "v2full", "v1_evaluator_full_fingerprint_sha256": "v1full",
               "model_revision": "rev", "label_vocab_sha256": "vocab", "v1_v2_tradeoff": {
                   "v1_gains_over_parent": 2, "v1_gains_retained_by_v2": 1, "v1_gain_retention_denominator": 2,
                   "v1_correct_cases_retained_by_v2": 1, "v1_correct_case_retention_denominator": 2,
                   "v1_gains_lost_by_v2": 1, "v1_correct_cases_lost_by_v2": 1,
                   "new_v2_gains_over_v1_and_parent": 1, "v2_fixed_v1_regressions": 0},
               "v1_identity_errors_fixed_by_v2": 1, "v1_false_deletion_cases_fixed_by_v2": 1,
               "v2_training_provenance": {"optimizer_updates": 100, "optimizer_update_attempts": 100,
                                          "skipped_optimizer_steps": 0, "examples_processed": 3200,
                                          "micro_batches_processed": 400},
               "environment": {"python": "3.14"}, "device": "cpu",
               "recommendation": "RUN V2 PASS-1 STAGE 3 DEV REGRESSION", "artifact_directory": "out"}
    rendered = report._render_report(
        summary={**summary, "parent_facts": facts, "v1_facts": facts, "v2_facts": facts},
        metrics={}, identity=identity, rows=[row], gains={}, decision="V2_FOCUSED_GATE_PASS",
        interpretation="Unseen and content gains remain above Parent with acceptable identity behavior.",
    )

    assert "V2_FOCUSED_GATE_PASS" in rendered
    assert "original 15-form Stage-3 TRAIN inventory" in rendered
    assert "Pass-1" in rendered
    assert "| Optional Pass-5 duplicate exact /100 | 31 | 31 | 31 |" in rendered
    assert "RUN V2 PASS-1 STAGE 3 DEV REGRESSION" in rendered


def test_metric_pass_five_does_not_repeat_pass_one() -> None:
    facts = {"by_pass": {"1": {"duplicate_corruptions": {"exact_count": 48}}, "5": {"duplicate_corruptions": {"exact_count": 42}}}}
    assert report._metric(facts, "duplicate_corruptions")["exact_count"] == 48
    assert report._metric(facts, "duplicate_corruptions", 5)["exact_count"] == 42
