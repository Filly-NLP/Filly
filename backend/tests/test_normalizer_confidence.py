import pytest

from app.services import normalizer as normalizer_service
from app.services.normalizer import FilipinoNormalizer


def _normalizer_with_candidates(monkeypatch, candidate_weights, distances, **kwargs):
    normalizer = FilipinoNormalizer(**kwargs)
    normalizer.vocabulary = set(candidate_weights)
    monkeypatch.setattr(normalizer, "_collect_candidates", lambda *_args: candidate_weights)
    monkeypatch.setattr(
        normalizer_service,
        "damerau_levenshtein_distance",
        lambda _source, candidate: distances[candidate],
    )
    return normalizer


def test_default_ranking_keeps_first_candidate_on_distance_tie(monkeypatch):
    normalizer = _normalizer_with_candidates(
        monkeypatch,
        {"first": 0.8, "second": 0.7},
        {"first": 1, "second": 1},
    )

    assert normalizer._normalize_automatic("source") == ("first", 1)
    assert normalizer.confidence_min_dld_margin is None
    assert normalizer.diagnostic_callback is None


def test_dld_margin_threshold_accepts_sufficient_separation_and_records_candidates(monkeypatch):
    diagnostics = []
    normalizer = _normalizer_with_candidates(
        monkeypatch,
        {"best": 0.6, "runner": 0.4},
        {"best": 1, "runner": 2},
        confidence_min_dld_margin=1,
        diagnostic_callback=diagnostics.append,
    )

    assert normalizer._normalize_automatic("source") == ("best", 1)
    assert diagnostics == [
        {
            "original_token": "source",
            "token_length": 6,
            "candidate_count": 2,
            "ranked_candidates": [
                {"candidate": "best", "dld": 1, "rule_weight": 0.6, "rank": 1},
                {"candidate": "runner", "dld": 2, "rule_weight": 0.4, "rank": 2},
            ],
            "best_candidate": "best",
            "best_dld": 1,
            "runner_up_candidate": "runner",
            "runner_up_dld": 2,
            "dld_margin": 1,
            "best_tied": False,
            "short_lt5_ed1_permits": True,
            "eligible": True,
            "action": "normalize",
            "decision_reason": "accepted",
        }
    ]


def test_tied_best_candidates_abstain_at_positive_margin_and_keep_stable_order(monkeypatch):
    diagnostics = []
    normalizer = _normalizer_with_candidates(
        monkeypatch,
        {"first": 0.1, "second": 0.9},
        {"first": 1, "second": 1},
        confidence_min_dld_margin=1,
        diagnostic_callback=diagnostics.append,
    )

    assert normalizer._normalize_automatic("source") == ("source", None)
    event = diagnostics[0]
    assert event["best_candidate"] == "first"
    assert event["runner_up_candidate"] == "second"
    assert event["dld_margin"] == 0
    assert event["best_tied"] is True
    assert event["action"] == "keep"
    assert event["decision_reason"] == "confidence_margin"


def test_single_candidate_has_no_runner_up_and_remains_accepted(monkeypatch):
    diagnostics = []
    normalizer = _normalizer_with_candidates(
        monkeypatch,
        {"only": 0.25},
        {"only": 1},
        confidence_min_dld_margin=3,
        diagnostic_callback=diagnostics.append,
    )

    assert normalizer._normalize_automatic("source") == ("only", 1)
    event = diagnostics[0]
    assert event["candidate_count"] == 1
    assert event["runner_up_candidate"] is None
    assert event["runner_up_dld"] is None
    assert event["dld_margin"] is None
    assert event["best_tied"] is False
    assert event["eligible"] is True


def test_no_vocabulary_valid_candidate_records_keep_reason(monkeypatch):
    diagnostics = []
    normalizer = _normalizer_with_candidates(
        monkeypatch,
        {"not-in-vocabulary": 0.2},
        {"not-in-vocabulary": 1},
        diagnostic_callback=diagnostics.append,
    )
    normalizer.vocabulary.clear()

    assert normalizer._normalize_automatic("source") == ("source", None)
    assert diagnostics[0]["ranked_candidates"] == []
    assert diagnostics[0]["candidate_count"] == 0
    assert diagnostics[0]["decision_reason"] == "no_viable_candidates"


def test_anchor_short_token_gate_runs_before_confidence_gate(monkeypatch):
    diagnostics = []
    normalizer = _normalizer_with_candidates(
        monkeypatch,
        {"candidate": 0.8, "other": 0.2},
        {"candidate": 2, "other": 4},
        minimum_token_length_for_dld2=5,
        confidence_min_dld_margin=1,
        diagnostic_callback=diagnostics.append,
    )

    assert normalizer._normalize_automatic("abc") == ("abc", None)
    event = diagnostics[0]
    assert event["short_lt5_ed1_permits"] is False
    assert event["dld_margin"] == 2
    assert event["decision_reason"] == "short_lt5_ed1"


def test_curated_mapping_bypasses_confidence_gate_and_diagnostics():
    diagnostics = []
    normalizer = FilipinoNormalizer(
        confidence_min_dld_margin=99,
        diagnostic_callback=diagnostics.append,
    )

    assert normalizer.normalize_word("naol") == "sana all"
    assert diagnostics == []


@pytest.mark.parametrize("value", [-1, True, 1.0])
def test_confidence_margin_threshold_must_be_nonnegative_integer(value):
    with pytest.raises(ValueError, match="confidence_min_dld_margin"):
        FilipinoNormalizer(confidence_min_dld_margin=value)


def test_diagnostic_records_are_deterministic(monkeypatch):
    def run_once():
        records = []
        normalizer = _normalizer_with_candidates(
            monkeypatch,
            {"second": 0.4, "first": 0.6},
            {"second": 2, "first": 1},
            confidence_min_dld_margin=1,
            diagnostic_callback=records.append,
        )
        normalizer._normalize_automatic("source")
        return records

    assert run_once() == run_once()
