from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "backend"))

from app.services.normalizer import FilipinoNormalizer  # noqa: E402
from reports.curated_ngram_investigation.unified_normalizer import (  # noqa: E402
    NormalizationCandidate,
    UnifiedNormalizer,
    inject_curated_mapping_set,
    make_candidate_d_normalizer,
)


def _reference_confidence(normalizer: FilipinoNormalizer, source: str):
    events = []
    prior = normalizer.diagnostic_callback
    normalizer.diagnostic_callback = events.append
    try:
        normalizer._normalize_automatic(source)
    finally:
        normalizer.diagnostic_callback = prior
    event = events[-1]
    ranked = event.get("ranked_candidates") or []
    weight = ranked[0].get("rule_weight") if ranked else None
    return {
        "best_dld": event["best_dld"],
        "margin": event.get("dld_margin"),
        "candidate_count": event["candidate_count"],
        "best_rule_weight": float(weight) if weight is not None else 0.0,
    }


def _candidate_d_reference(text: str, normalizer: FilipinoNormalizer):
    """Execute the current unbudgeted API and the frozen Candidate D ordering."""
    _unbudgeted, changes = normalizer.normalize_text(text)
    operations = []
    for change in changes:
        kind = "curated" if change.strategy == "curated_rule" else "automatic"
        operations.append(
            {
                "kind": kind,
                "source": change.word,
                "suggestion": change.suggestion,
                "start": change.start,
                "end": change.end,
                "confidence": (
                    None if kind == "curated" else _reference_confidence(normalizer, change.word)
                ),
            }
        )

    def key(operation):
        if operation["kind"] == "curated":
            return (
                0,
                operation["start"],
                operation["end"],
                operation["source"].casefold(),
                operation["suggestion"].casefold(),
            )
        confidence = operation["confidence"]
        margin = confidence["margin"]
        return (
            1,
            confidence["best_dld"],
            -(float("inf") if margin is None else margin),
            confidence["candidate_count"],
            -confidence["best_rule_weight"],
            operation["start"],
            operation["end"],
            operation["source"].casefold(),
            operation["suggestion"].casefold(),
        )

    selected = min(operations, key=key) if operations else None
    if selected is None:
        return text, None
    output = text[: selected["start"]] + selected["suggestion"] + text[selected["end"] :]
    return output, selected


def _small_curated_normalizer(*, margin=None, minimum_length=None):
    normalizer = FilipinoNormalizer(
        confidence_min_dld_margin=margin,
        minimum_token_length_for_dld2=minimum_length,
    )
    normalizer.curated_mappings = {
        "naol": {
            "normalized": "sana all",
            "source_id": "test-curated:naol",
            "source_ids": ["test-curated:naol"],
            "category": "slang",
        }
    }
    normalizer._curated_pattern = normalizer._compile_curated_pattern(normalizer.curated_mappings)
    return normalizer


@pytest.fixture(scope="module")
def candidate_d_normalizer():
    return make_candidate_d_normalizer()


def test_candidate_d_parity_on_frozen_resource_edge_cases(candidate_d_normalizer):
    normalizer = candidate_d_normalizer
    experimental = UnifiedNormalizer(normalizer)
    cases = [
        "naol",
        "prang",
        "WER NA U?",
        "(Naol!),",
        "naol ... naol",
        "aq naol",
        "musta",
        "qzxv",
    ]
    for text in cases:
        expected_text, expected = _candidate_d_reference(text, normalizer)
        actual = experimental.normalize(text)
        assert actual.text == expected_text, text
        if expected is None:
            assert actual.selected is None, text
        else:
            assert actual.selected is not None, text
            assert (
                actual.selected.kind,
                actual.selected.start,
                actual.selected.end,
                actual.selected.source,
                actual.selected.replacement,
            ) == (
                "CURATED" if expected["kind"] == "curated" else "AUTO_NGRAM",
                expected["start"],
                expected["end"],
                expected["source"],
                expected["suggestion"],
            )
    assert experimental.normalize("naol").to_dict() == experimental.normalize("naol").to_dict()


def test_auto_candidates_use_native_generator_and_keep_confidence_provenance():
    normalizer = FilipinoNormalizer(use_curated_mappings=False)
    result = UnifiedNormalizer(normalizer).normalize("AQ!")
    assert result.text == "AKO!"
    assert result.operation_count == 1
    assert result.selected is not None
    assert result.selected.kind == "AUTO_NGRAM"
    assert result.selected.provenance == "AUTO_NGRAM"
    assert result.selected.rule_id is None
    assert result.selected.confidence == {
        "best_dld": 2,
        "margin": None,
        "candidate_count": 1,
        "best_rule_weight": 0.125,
    }


def test_multiple_automatic_candidates_share_confidence_selector():
    normalizer = FilipinoNormalizer(use_curated_mappings=False)
    result = UnifiedNormalizer(normalizer).normalize("aq pra")
    assert result.text == "aq para"
    assert result.selected is not None
    assert (result.selected.source, result.selected.replacement) == ("pra", "para")
    assert result.selected.confidence["best_dld"] < next(
        candidate.confidence["best_dld"]
        for candidate in result.suppressed
        if candidate.kind == "AUTO_NGRAM"
    )


def test_curated_candidates_keep_category_and_source_ids(candidate_d_normalizer):
    result = UnifiedNormalizer(candidate_d_normalizer).normalize("NAOL")
    assert result.text == "SANA ALL"
    assert result.selected is not None
    assert result.selected.kind == "CURATED"
    assert result.selected.provenance == "CURATED_SLANG"
    assert result.selected.rule_id == "0158"
    assert "0158" in result.selected.source_ids
    assert result.selected.confidence is None


def test_curated_wins_over_auto_on_different_spans_under_source_policy():
    normalizer = _small_curated_normalizer()
    result = UnifiedNormalizer(normalizer).normalize("aq naol")
    assert result.text == "aq sana all"
    assert result.selected is not None
    assert result.selected.kind == "CURATED"
    auto = next(candidate for candidate in result.suppressed if candidate.kind == "AUTO_NGRAM")
    assert auto.status == "OPERATION_BUDGET_SUPPRESSED"
    assert result.operation_count == 1


def test_same_span_candidates_share_resolution_and_curated_wins():
    normalizer = _small_curated_normalizer()
    result = UnifiedNormalizer(normalizer).normalize("naol")
    assert result.text == "sana all"
    assert result.selected is not None and result.selected.kind == "CURATED"
    auto = next(candidate for candidate in result.candidates if candidate.kind == "AUTO_NGRAM")
    assert auto.suppression_reason == "overlaps_curated_match"
    assert auto.suppressed_by == (result.selected.candidate_id,)


def test_curated_multiword_phrase_is_one_original_span_operation(candidate_d_normalizer):
    text = '"WER NA U?"'
    result = UnifiedNormalizer(candidate_d_normalizer).normalize(text)
    assert result.text == '"NASAAN KA NA?"'
    assert result.operation_count == 1
    assert result.selected is not None
    assert result.selected.kind == "CURATED"
    assert result.selected.source == "WER NA U?"
    assert result.selected.start == 1
    assert result.selected.end == len(text) - 1


def test_identity_curated_match_masks_automatic_candidate():
    normalizer = FilipinoNormalizer()
    normalizer.curated_mappings = {
        "kc": {
            "normalized": "kc",
            "source_id": "test-identity:kc",
            "source_ids": ["test-identity:kc"],
            "category": "abbreviation_curated",
        }
    }
    normalizer._curated_pattern = normalizer._compile_curated_pattern(normalizer.curated_mappings)
    result = UnifiedNormalizer(normalizer).normalize("kc")
    assert result.text == "kc"
    assert result.selected is None
    blocker = next(candidate for candidate in result.candidates if candidate.kind == "CURATED")
    auto = next(candidate for candidate in result.candidates if candidate.kind == "AUTO_NGRAM")
    assert blocker.no_op and blocker.status == "IDENTITY_BLOCKER"
    assert auto.suppression_reason == "overlaps_curated_match"


def test_short_token_gate_and_confidence_gate_remain_automatic_only():
    normalizer = make_candidate_d_normalizer()
    normalizer.use_curated_mappings = False
    result = UnifiedNormalizer(normalizer).normalize("tlga")
    assert result.text == "tlga"
    short = next(candidate for candidate in result.candidates if candidate.kind == "AUTO_NGRAM")
    assert short.eligible is False
    assert short.decision_reason == "short_lt5_ed1"

    result = UnifiedNormalizer(normalizer).normalize("kse")
    assert result.text == "kse"
    low_margin = next(candidate for candidate in result.candidates if candidate.kind == "AUTO_NGRAM")
    assert low_margin.eligible is False
    assert low_margin.decision_reason == "confidence_margin"
    assert low_margin.confidence["margin"] < 3


def test_no_candidate_and_unmatched_punctuation_preserve_input(candidate_d_normalizer):
    result = UnifiedNormalizer(candidate_d_normalizer).normalize("qzxv, 123!")
    assert result.text == "qzxv, 123!"
    assert result.selected is None
    assert result.operation_budget_outcome == "NO_ELIGIBLE_OPERATION"


def test_budget_suppresses_repeated_curated_matches_with_original_offsets(candidate_d_normalizer):
    result = UnifiedNormalizer(candidate_d_normalizer).normalize("naol ... naol")
    assert result.text == "sana all ... naol"
    assert result.operation_count == 1
    assert result.selected is not None and result.selected.start == 0
    budgeted = [
        candidate for candidate in result.suppressed
        if candidate.status == "OPERATION_BUDGET_SUPPRESSED"
    ]
    assert len(budgeted) == 1
    assert (budgeted[0].source, budgeted[0].start, budgeted[0].end) == ("naol", 9, 13)


def test_category_collision_fails_closed_during_rule_source_compilation():
    normalizer = FilipinoNormalizer()
    payload = {
        "accepted": {
            "abbreviation": [{"noisy_form": "zqtest", "canonical_form": "target-a"}],
            "spelling_variation": [{"noisy_form": "ZQTEST", "canonical_form": "target-b"}],
        }
    }
    with pytest.raises(ValueError, match="duplicate or cross-category"):
        inject_curated_mapping_set(normalizer, payload)


def test_deterministic_tie_break_prefers_earliest_automatic_span():
    def automatic(candidate_id, start, source):
        return NormalizationCandidate(
            candidate_id=candidate_id,
            kind="AUTO_NGRAM",
            start=start,
            end=start + len(source),
            source=source,
            replacement=source + "x",
            provenance="AUTO_NGRAM",
            rule_category=None,
            rule_id=None,
            source_ids=(),
            confidence={"best_dld": 1, "margin": 2, "candidate_count": 2, "best_rule_weight": 0.5},
            eligible=True,
            no_op=False,
            blocks_overlaps=False,
            decision_reason="accepted",
            status="ELIGIBLE",
        )

    first = automatic("first", 0, "aa")
    second = automatic("second", 5, "bb")
    resolution = UnifiedNormalizer(FilipinoNormalizer()).resolve_overlaps([second, first])
    selected, suppressed = UnifiedNormalizer(FilipinoNormalizer()).select_candidate(resolution)
    assert selected is not None and selected.candidate_id == first.candidate_id
    assert selected.status == "SELECTED"
    assert selected.start == first.start
    assert len(suppressed) == 1 and suppressed[0].status == "OPERATION_BUDGET_SUPPRESSED"


def test_diagnostic_callback_is_not_mutated_by_candidate_generation():
    events = []
    normalizer = FilipinoNormalizer(use_curated_mappings=False, diagnostic_callback=events.append)
    callback = normalizer.diagnostic_callback
    result = UnifiedNormalizer(normalizer).normalize("aq")
    assert normalizer.diagnostic_callback is callback
    assert events
    assert result.selected is not None
