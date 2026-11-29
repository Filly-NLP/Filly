from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


SCRIPT = Path(__file__).with_name("detailed_confidence_analysis.py")
SPEC = spec_from_file_location("detailed_confidence_analysis", SCRIPT)
analysis = module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def test_margin_grouping_distinguishes_no_candidate_single_tie_and_gaps():
    assert analysis.margin_bucket({"candidate_count": "0", "dld_margin": ""}) == "no_candidate"
    assert analysis.margin_bucket({"candidate_count": "1", "best_candidate": "x", "dld_margin": ""}) == "single_candidate"
    assert analysis.margin_bucket({"candidate_count": "2", "best_candidate": "x", "dld_margin": "0"}) == "tie_margin_0"
    assert analysis.margin_bucket({"candidate_count": "2", "best_candidate": "x", "dld_margin": "1"}) == "margin_1"
    assert analysis.margin_bucket({"candidate_count": "2", "best_candidate": "x", "dld_margin": "2"}) == "margin_2"
    assert analysis.margin_bucket({"candidate_count": "8", "best_candidate": "x", "dld_margin": "4"}) == "margin_3_plus"


def test_sentence_transition_classification_and_mcnemar_helpers():
    assert analysis.exact_transition(False, True) == "incorrect_to_correct"
    assert analysis.exact_transition(True, False) == "correct_to_incorrect"
    assert analysis.exact_transition(False, False) == "unchanged_incorrect"
    assert analysis.exact_transition(True, True) == "unchanged_correct"
    assert analysis.exact_mcnemar_p(4, 0) == 0.125
    assert analysis.holm_adjust([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_gold_tag_incidence_counts_multitag_rows_once_in_each_group():
    prepared = {
        "s1": {"expected_gec_tags_json": '["$A", "$B"]', "grammar_target": "ok"},
        "s2": {"expected_gec_tags_json": '["$B"]', "grammar_target": "ok"},
    }
    old = {
        sample: {"non_normalized_gec_output": "bad", "normalized_gec_output": "bad"}
        for sample in prepared
    }
    predictions = {
        (candidate, sample): {
            "candidate_gec_output": (
                "ok" if candidate == analysis.CANDIDATES[3] and sample == "s1" else "bad"
            )
        }
        for candidate in analysis.CANDIDATES
        for sample in prepared
    }
    metrics, tests = analysis.per_tag_analysis({"prepared": prepared, "old": old, "predictions": predictions})
    by_tag = {row["tag"]: row for row in metrics}
    assert by_tag["$A"]["support"] == 1
    assert by_tag["$B"]["support"] == 2
    assert by_tag["$A"]["strong_exact_count"] == 1
    assert by_tag["$B"]["strong_exact_count"] == 1
    assert by_tag["$A"]["strong_minus_anchor_exact_pp"] == 100
    assert not any("precision" in key.lower() or "recall" in key.lower() for key in by_tag["$A"])
    assert tests == []  # both groups are below the frozen support-30 test threshold
