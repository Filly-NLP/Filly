from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))
from scripts import evaluate_duplicate_bounded_focused as focused


def _prediction(
    case: dict,
    output: str,
    pieces: tuple[int, ...] = (1, 1),
    pass_outputs: tuple[str, ...] | None = None,
) -> dict:
    return {
        "case_id": case["case_id"],
        "source_text": case["source_text"],
        "target_text": case["target_text"],
        "passes": [{"output_text": value} for value in (pass_outputs or (output,) * 5)],
        "topk_focus": [{"subword_piece_count": value} for value in pieces],
    }


def test_group_metrics_and_combined_counts_use_authoritative_exact_count() -> None:
    summary = {
        "by_pass": {
            "1": {
                "seen": {"n": 3, "exact_count": 2, "tp": 2, "fp": 1, "fn": 1,
                         "precision": 2 / 3, "recall": 2 / 3, "f0_5": 2 / 3},
                "unseen": {"n": 2, "exact_count": 1, "tp": 1, "fp": 0, "fn": 1,
                           "precision": 1.0, "recall": 0.5, "f0_5": 0.8333333333333334},
            }
        }
    }
    seen = focused._group_metrics(summary, 1, "seen")
    unseen = focused._group_metrics(summary, 1, "unseen")
    combined = focused._combine_metric_counts([seen, unseen])

    assert seen["exact_matches"] == 2
    assert unseen["exact_matches"] == 1
    assert combined["n"] == 5
    assert combined["exact_matches"] == 3
    assert combined["tp"] == 3
    assert combined["fp"] == 1
    assert combined["fn"] == 2


def test_case_comparison_classifies_pass5_and_keeps_prespecified_groups() -> None:
    cases = [
        {
            "case_id": "gain", "case_type": "new_duplicate_corruption",
            "source_text": "ang ang bahay", "target_text": "ang bahay",
            "duplicate_source_span": {"text": "ang"}, "target_class": "function",
            "stratum": "initial_function",
        },
        {
            "case_id": "loss", "case_type": "new_duplicate_corruption",
            "source_text": "bagay bagay ito", "target_text": "bagay ito",
            "duplicate_source_span": {"text": "bagay"}, "target_class": "content",
            "stratum": "punctuation_function",
        },
        {
            "case_id": "late-loss", "case_type": "new_duplicate_corruption",
            "source_text": "mabuti mabuti ito", "target_text": "mabuti ito",
            "duplicate_source_span": {"text": "mabuti"}, "target_class": "content",
            "stratum": "interior_content",
        },
        {
            "case_id": "control", "case_type": "identity_repeat",
            "source_text": "sa sa bahay", "target_text": "sa sa bahay",
            "target_class": "control", "stratum": "identity_repeat",
        },
    ]
    parent = [
        _prediction(cases[0], "ang ang bahay"),
        _prediction(cases[1], "bagay ito", (2, 2)),
        _prediction(cases[2], "mabuti ito"),
        _prediction(cases[3], "sa sa bahay"),
    ]
    candidate = [
        _prediction(cases[0], "ang bahay"),
        _prediction(cases[1], "bagay bagay ito", (2, 2)),
        _prediction(cases[2], "mabuti ito", pass_outputs=("mabuti ito", "mabuti mabuti ito", "mabuti mabuti ito", "mabuti mabuti ito", "mabuti mabuti ito")),
        _prediction(cases[3], "sa sa bahay"),
    ]
    rows = focused._paired_rows(cases, parent, candidate, Counter({"ang": 2}), "a" * 64, "b" * 64)

    assert [row["classification"] for row in rows] == ["improvement", "regression", "regression", "unchanged_correct"]
    assert rows[0]["seen_unseen"] == "seen"
    assert rows[0]["function_content"] == "function"
    assert rows[0]["position_group"] == "sentence-initial"
    assert rows[1]["seen_unseen"] == "unseen"
    assert rows[1]["tokenization_group"] == "multi-subword"
    assert rows[1]["position_group"] == "punctuation-adjacent"
    assert rows[1]["regression_timing"] == "Pass 1"
    assert rows[2]["regression_timing"] == "Pass 2"
    assert rows[0]["parent_checkpoint_sha256"] == "a" * 64
    assert rows[0]["candidate_checkpoint_sha256"] == "b" * 64
    analysis = focused._regression_analysis(rows)
    assert analysis["total"] == 2
    assert analysis["already_present_at_pass1"] == 1
    assert analysis["appeared_only_during_passes2_to5"] == 1


def test_benchmark_samples_all_prespecified_strata_and_both_controls() -> None:
    cases = [
        {"case_id": str(index), "stratum": group, "case_type": "new_duplicate_corruption"}
        for index, group in enumerate((
            "interior_function", "interior_content", "initial_function", "initial_content",
            "punctuation_function", "final_content",
        ))
    ]
    cases.extend([
        {"case_id": "repeat", "stratum": "identity_repeat", "case_type": "identity_repeat"},
        {"case_id": "plain", "stratum": "identity_plain", "case_type": "identity_plain"},
    ])
    indices = focused._benchmark_indices(cases)
    assert indices == list(range(8))
