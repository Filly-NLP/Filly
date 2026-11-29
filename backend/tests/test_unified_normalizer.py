from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from app.services.normalizer import FilipinoNormalizer
from app.services.unified_normalizer import (
    AutomaticNgramCandidateProvider,
    CandidateOverlapResolver,
    DeterministicCandidateSelector,
    NormalizationCandidate,
    UnifiedFilipinoNormalizer,
    build_candidate_d_normalizer,
)


class _StubNormalizer(FilipinoNormalizer):
    def _normalize_automatic(self, word):
        replacement = {"aq": "ako", "foo": "fuu", "same": "sam"}.get(word.lower(), word)
        eligible = replacement != word
        if self.diagnostic_callback is not None:
            self.diagnostic_callback({
                "original_token": word,
                "candidate_count": 2 if eligible else 0,
                "ranked_candidates": [
                    {"candidate": replacement, "dld": 1, "rule_weight": 0.8, "rank": 1},
                    {"candidate": "other", "dld": 5, "rule_weight": 0.2, "rank": 2},
                ] if eligible else [],
                "best_candidate": replacement if eligible else None,
                "best_dld": 1 if eligible else None,
                "runner_up_candidate": "other" if eligible else None,
                "runner_up_dld": 5 if eligible else None,
                "dld_margin": 4 if eligible else None,
                "eligible": eligible,
                "decision_reason": "accepted" if eligible else "original_in_vocabulary",
            })
        return replacement, 1 if eligible else None


def _normalizer(callback=None):
    value = _StubNormalizer(
        max_edit_distance=2,
        minimum_token_length_for_dld2=5,
        confidence_min_dld_margin=3,
        diagnostic_callback=callback,
    )
    value.curated_mappings = {
        "one": {
            "normalized": "uno",
            "source_id": "curated:one",
            "source_ids": ["curated:one", "curated:one-copy"],
            "category": "abbreviation_curated",
        },
        "same": {
            "normalized": "same",
            "source_id": "curated:same",
            "source_ids": ["curated:same"],
            "category": "spelling_variation_curated",
        },
    }
    value._curated_pattern = value._compile_curated_pattern(value.curated_mappings)

    return value


def _candidate(**overrides):
    fields = dict(
        candidate_id="future:1",
        kind="FUTURE_PROVIDER",
        start=0,
        end=3,
        source="bad",
        replacement="good",
        provenance="FUTURE_PROVIDER",
        rule_category=None,
        rule_id=None,
        source_ids=(),
        confidence=None,
        eligible=True,
        no_op=False,
        blocks_overlaps=True,
        selectable=True,
        selection_priority=0,
        selection_key=(0, 0, "bad", "good"),
        decision_reason="provider_accept",
    )
    fields.update(overrides)
    return NormalizationCandidate(**fields)


def test_identity_curated_rule_blocks_automatic_without_spending_budget():
    result = UnifiedFilipinoNormalizer(_normalizer()).normalize_with_trace("same")

    assert result.text == "same"
    assert result.operation_count == 0
    curated = next(item for item in result.candidates if item.kind == "CURATED")
    automatic = next(item for item in result.candidates if item.kind == "AUTO_NGRAM")
    assert curated.status == "IDENTITY_BLOCKER"
    assert curated.selectable is False
    assert curated.blocks_overlaps is True
    assert automatic.status == "OVERLAP_SUPPRESSED"
    assert automatic.suppressed_by == (curated.candidate_id,)


def test_total_one_operation_budget_spans_multiple_sentences_and_prefers_curated():
    normalizer = _normalizer()
    pipeline = UnifiedFilipinoNormalizer(normalizer)
    result = pipeline.normalize_with_trace("aq. one! aq")

    assert result.text == "aq. uno! aq"
    assert result.operation_count == 1
    assert result.selected is not None
    assert result.selected.kind == "CURATED"
    assert result.selected.source_ids == ("curated:one", "curated:one-copy")
    assert sum(item.status == "OPERATION_BUDGET_SUPPRESSED" for item in result.candidates) == 2


def test_resolver_and_selector_use_candidate_capabilities_without_source_switches():
    blocker = _candidate(candidate_id="blocker", start=2, end=5, blocks_overlaps=True,
                         selectable=False, no_op=True, eligible=False)
    overlapping = _candidate(candidate_id="overlapping", start=3, end=6,
                             blocks_overlaps=False, selection_priority=1,
                             selection_key=(1,), kind="UNRELATED_PROVIDER")
    independent = _candidate(candidate_id="independent", start=8, end=11,
                             blocks_overlaps=False, selection_priority=7,
                             selection_key=(8,), kind="ANOTHER_PROVIDER")

    resolved = CandidateOverlapResolver.resolve([blocker, overlapping, independent])
    selected, suppressed = DeterministicCandidateSelector.select(resolved)

    assert [item.candidate_id for item in selected] == ["independent"]
    assert next(item for item in resolved.candidates if item.candidate_id == "overlapping").status == "OVERLAP_SUPPRESSED"
    assert {item.candidate_id for item in suppressed} == {"blocker", "overlapping"}


def test_overlapping_blockers_do_not_suppress_each_other():
    first = _candidate(candidate_id="first-blocker", start=0, end=4)
    second = _candidate(candidate_id="second-blocker", start=2, end=6,
                        selection_priority=1, selection_key=(1,))

    resolution = CandidateOverlapResolver.resolve([first, second])

    assert all(item.status == "ELIGIBLE" for item in resolution.candidates)


def test_callback_isolation_and_payload_consistency_under_concurrent_calls():
    callbacks = []
    normalizer = _normalizer(callbacks.append)
    wrapper = UnifiedFilipinoNormalizer(normalizer)
    callback_before = normalizer.diagnostic_callback

    texts = ["aq one", "foo", "aq"] * 12
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(wrapper.normalize_with_trace, texts))

    assert len(results) == len(texts)
    assert normalizer.diagnostic_callback is callback_before
    assert len(callbacks) == sum(text.count("aq") + text.count("foo") for text in texts)
    assert all(isinstance(event["original_token"], str) for event in callbacks)
    assert all(event["ranked_candidates"] is not None for event in callbacks)
    assert all(event["original_token"].casefold() != "one" for event in callbacks)


def test_callback_skips_tokens_masked_by_changed_or_identity_curated_matches():
    callbacks = []
    wrapper = UnifiedFilipinoNormalizer(_normalizer(callbacks.append))

    result = wrapper.normalize_with_trace("same aq")

    assert result.operation_count == 1
    assert [event["original_token"] for event in callbacks] == ["aq"]


def test_word_apis_delegate_to_legacy_behavior_and_text_shape_stays_compatible():
    normalizer = _normalizer()
    wrapper = UnifiedFilipinoNormalizer(normalizer)
    assert wrapper.normalize_word("AQ") == normalizer.normalize_word("AQ")
    assert wrapper.explain_word("AQ") == normalizer.explain_word("AQ")

    output, changes = wrapper.normalize_text("aq and xx")
    assert output == "ako and xx"
    assert len(changes) == 1
    assert changes[0].word == "aq"
    assert changes[0].suggestion == "ako"
    assert changes[0].start == 0 and changes[0].end == 2


def test_candidate_d_factory_pins_mapping_source_and_thresholds():
    wrapper = build_candidate_d_normalizer()
    legacy = FilipinoNormalizer()
    assert wrapper.normalizer.max_edit_distance == 2
    assert wrapper.normalizer.minimum_token_length_for_dld2 == 5
    assert wrapper.normalizer.confidence_min_dld_margin == 3
    assert len(wrapper.normalizer.curated_mappings) >= 300
    assert wrapper.normalizer._resource_signature[0].name == "rules.json"
    assert wrapper.normalize_word("b") == legacy.normalize_word("b")
    assert wrapper.explain_word("b") == legacy.explain_word("b")
    assert wrapper.normalize_text("b")[0] == "ba"


def test_automatic_provider_keeps_native_candidate_count_and_rule_weight_evidence():
    candidates = AutomaticNgramCandidateProvider.provide("aq", _normalizer())

    assert len(candidates) == 1
    assert candidates[0].confidence == {
        "best_dld": 1,
        "margin": 4,
        "candidate_count": 2,
        "best_rule_weight": 0.8,
    }
