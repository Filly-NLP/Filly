from __future__ import annotations

import pytest

import app.services.gec as gec_module
from app.services.gec import GECService, _sanitize_predicted_labels
from app.services.gec_checkpoint.predictor import TokenLabelPrediction
from app.services.gec_checkpoint.tokenizer import tokenize_with_offsets
from app.services.gec_checkpoint.transforms import (
    KEEP,
    UnsupportedEditLabel,
    _apply_single,
    apply_labels_to_text,
)


class FixedPredictor:
    def __init__(self, *predictions: TokenLabelPrediction):
        self.predictions = predictions

    def predict(self, sentences, *, batch_size):
        assert batch_size == 32
        assert len(sentences) == len(self.predictions)
        return list(self.predictions)


def prediction(labels: tuple[str, ...]) -> TokenLabelPrediction:
    return TokenLabelPrediction(
        labels=labels,
        detection_error_probabilities=tuple(0.8 if label != KEEP else 0.1 for label in labels),
        error_flags=tuple(label != KEEP for label in labels),
        corrected=any(label != KEEP for label in labels),
    )


def service_for(sentence: str, labels: tuple[str, ...]) -> GECService:
    service = object.__new__(GECService)
    service.predictor = FixedPredictor(prediction(labels))
    service.metadata = {"fixture": "fixed-prediction"}
    service.iterations = 1
    assert len(tokenize_with_offsets(sentence).tokens) == len(labels)
    return service


def labels_with(sentence: str, **edits: str) -> tuple[str, ...]:
    tokens = tokenize_with_offsets(sentence).tokens
    labels = [KEEP] * len(tokens)
    for index, label in edits.items():
        labels[int(index)] = label
    return tuple(labels)


def test_confirmed_nanaman_prediction_is_audited_and_effective_keep():
    sentence = (
        "Proud na proud nanaman siyempre ang kanyang mga magulang na sina Manny "
        "at Jinkee at ibinandera agad ang kanyang achievement sa social media."
    )
    labels = labels_with(sentence, **{"3": "$TRANSFORM_SPLIT_SPACE@pa%20rin"})

    with pytest.raises(UnsupportedEditLabel, match="split the source token exactly"):
        apply_labels_to_text(sentence, labels)

    result = service_for(sentence, labels).correct_iteratively(sentence, iterations=2)
    pass_result = result.passes[0]

    assert result.corrected_text == sentence
    assert pass_result.labels == tuple(KEEP for _ in labels)
    assert pass_result.changes == ()
    assert pass_result.rejected_predictions == (
        gec_module.GECRejectedPrediction(
            token_index=3,
            source_token="nanaman",
            predicted_label="$TRANSFORM_SPLIT_SPACE@pa%20rin",
            effective_label=KEEP,
            reason="$TRANSFORM_SPLIT_SPACE@pa%20rin output must split the source token exactly",
        ),
    )
    assert result.metadata["fixture"] == "fixed-prediction"
    assert result.passes[1].rejected_predictions == pass_result.rejected_predictions
    assert [entry["iteration"] for entry in result.metadata["rejected_predictions"]] == [1, 2]
    assert all(entry["token_index"] == 3 for entry in result.metadata["rejected_predictions"])


def test_valid_split_and_valid_merge_keep_legacy_output_and_changes():
    split_text = "parin"
    split_labels = ("$TRANSFORM_SPLIT_SPACE@pa%20rin",)
    effective, output, rejected = _sanitize_predicted_labels(split_text, split_labels)
    assert effective == split_labels
    assert output == "pa rin"
    assert rejected == ()

    merge_text = "pa rin"
    merge_labels = ("$MERGE_SPACE@2", "$DELETE")
    effective, output, rejected = _sanitize_predicted_labels(merge_text, merge_labels)
    assert effective == merge_labels
    assert output == apply_labels_to_text(merge_text, merge_labels) == "parin"
    assert rejected == ()

    result = service_for(merge_text, merge_labels).correct_once(merge_text)
    assert result.labels == merge_labels
    assert result.output_text == "parin"
    assert [(change.original, change.correction, change.label) for change in result.changes] == [
        ("pa rin", "parin", "$MERGE_SPACE@2")
    ]
    assert result.rejected_predictions == ()

    service = service_for(merge_text, merge_labels)
    iterated = service.correct_iteratively(merge_text, iterations=1)
    assert iterated.metadata == service.metadata


def test_valid_merge_survives_fallback_for_an_unrelated_invalid_transform():
    sentence = "pa rin nanaman"
    labels = (
        "$MERGE_SPACE@2",
        "$DELETE",
        "$TRANSFORM_SPLIT_SPACE@ma%20nan",
    )

    result = service_for(sentence, labels).correct_once(sentence)

    assert result.output_text == "parin nanaman"
    assert result.labels == ("$MERGE_SPACE@2", "$DELETE", KEEP)
    assert [(change.original, change.correction) for change in result.changes] == [
        ("pa rin", "parin")
    ]
    assert [item.token_index for item in result.rejected_predictions] == [2]
    probabilities = prediction(labels).detection_error_probabilities
    assert result.output_text == apply_labels_to_text(sentence, result.labels)
    assert result.changes == gec_module._change_records(
        sentence, result.labels, probabilities, iteration=1
    )


def test_valid_transform_is_preserved_alongside_an_invalid_transform():
    sentence = "parin nanaman"
    labels = (
        "$TRANSFORM_SPLIT_SPACE@pa%20rin",
        "$TRANSFORM_SPLIT_SPACE@pa%20rin",
    )

    result = service_for(sentence, labels).correct_once(sentence)

    assert result.output_text == "pa rin nanaman"
    assert result.labels == ("$TRANSFORM_SPLIT_SPACE@pa%20rin", KEEP)
    assert len(result.changes) == 1
    assert result.changes[0].label == "$TRANSFORM_SPLIT_SPACE@pa%20rin"
    assert result.output_text == apply_labels_to_text(sentence, result.labels)
    assert result.changes == gec_module._change_records(
        sentence,
        result.labels,
        prediction(labels).detection_error_probabilities,
        iteration=1,
    )


def test_rejection_token_index_is_global_across_sentence_predictions():
    first = ("$TRANSFORM_SPLIT_SPACE@pa%20rin", KEEP)
    second = ("$TRANSFORM_SPLIT_SPACE@pa%20rin", KEEP)
    service = object.__new__(GECService)
    service.predictor = FixedPredictor(prediction(first), prediction(second))
    service.metadata = {"fixture": "fixed-prediction"}
    service.iterations = 1

    result = service.correct_iteratively("parin. nanaman.", iterations=1)

    assert result.corrected_text == "pa rin. nanaman."
    assert result.passes[0].rejected_predictions[0].token_index == 2
    assert result.metadata["rejected_predictions"][0]["token_index"] == 2
    assert result.metadata["rejected_predictions"][0]["iteration"] == 1


def test_invalid_merge_rejects_its_delete_neighbors_atomically():
    sentence = "sila , umuwi"
    labels = ("$MERGE_SPACE@2", "$DELETE", KEEP)

    result = service_for(sentence, labels).correct_once(sentence)

    assert result.output_text == sentence
    assert result.labels == (KEEP, KEEP, KEEP)
    assert result.changes == ()
    assert [
        (item.token_index, item.predicted_label, item.effective_label)
        for item in result.rejected_predictions
    ] == [(0, "$MERGE_SPACE@2", KEEP), (1, "$DELETE", KEEP)]


def test_invalid_merge_preserves_valid_neighbor_edit_and_owned_delete():
    sentence = "pa rin siya"
    labels = ("$MERGE_SPACE@3", "$REPLACE_daw", "$DELETE")

    result = service_for(sentence, labels).correct_once(sentence)

    assert result.output_text == "pa daw siya"
    assert result.labels == (KEEP, "$REPLACE_daw", KEEP)
    assert [(change.original, change.correction) for change in result.changes] == [("rin", "daw")]
    assert [item.token_index for item in result.rejected_predictions] == [0, 2]


def test_invalid_outer_merge_keeps_valid_inner_merge_and_its_delete():
    labels = ("$MERGE_SPACE@3", KEEP, "$MERGE_SPACE@2", "$DELETE")
    sentence = "pa ay rin siya"

    result = service_for(sentence, labels).correct_once(sentence)

    assert result.output_text == "pa ay rinsiya"
    assert result.labels == (KEEP, KEEP, "$MERGE_SPACE@2", "$DELETE")
    assert [item.token_index for item in result.rejected_predictions] == [0]


def test_out_of_range_merge_rejects_available_delete_slots():
    sentence = "pa rin"
    labels = ("$MERGE_SPACE@4", "$DELETE")

    effective, output, rejected = _sanitize_predicted_labels(sentence, labels)

    assert effective == (KEEP, KEEP)
    assert output == sentence
    assert [item.token_index for item in rejected] == [0, 1]


def test_other_invalid_source_dependent_transform_falls_back_to_keep():
    effective, output, rejected = _sanitize_predicted_labels(
        "nanaman", ("$TRANSFORM_SPLIT_HYPHEN",)
    )

    assert effective == (KEEP,)
    assert output == "nanaman"
    assert rejected[0].reason == "$TRANSFORM_SPLIT_HYPHEN requires a hyphenated source token"


def test_valid_all_keep_and_raw_gap_sequences_preserve_legacy_trace():
    text = "A    B C"
    all_keep = (KEEP, KEEP, KEEP)
    effective, output, rejected = _sanitize_predicted_labels(text, all_keep)
    assert effective == all_keep
    assert output == apply_labels_to_text(text, all_keep) == text
    assert rejected == ()

    raw_gap_label = "$ADD_PUNC_PERIOD@gap:%20,"
    labels = (raw_gap_label, "$DELETE", KEEP)
    result = service_for(text, labels).correct_once(text)
    strict_changes = gec_module._change_records(
        text,
        labels,
        prediction(labels).detection_error_probabilities,
        iteration=1,
    )
    assert result.output_text == apply_labels_to_text(text, labels) == "A .C"
    assert result.labels == labels
    assert result.changes == strict_changes
    assert result.rejected_predictions == ()


def test_recovery_does_not_swallow_unexpected_replay_errors(monkeypatch):
    def fail_unexpectedly(_text, _labels):
        raise RuntimeError("broken replay invariant")

    monkeypatch.setattr(gec_module, "apply_labels_to_text", fail_unexpectedly)

    with pytest.raises(RuntimeError, match="broken replay invariant"):
        _sanitize_predicted_labels("nanaman", ("$TRANSFORM_SPLIT_SPACE@pa%20rin",))


def test_recovery_does_not_swallow_errors_during_isolated_probe(monkeypatch):
    calls = 0

    def fail_after_initial_rejection(_text, _labels):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise UnsupportedEditLabel("initial source-dependent failure")
        raise RuntimeError("isolated replay invariant failed")

    monkeypatch.setattr(gec_module, "apply_labels_to_text", fail_after_initial_rejection)

    with pytest.raises(RuntimeError, match="isolated replay invariant failed"):
        _sanitize_predicted_labels("nanaman", ("$TRANSFORM_SPLIT_SPACE@pa%20rin",))


def test_interacting_valid_edits_reject_one_deterministic_operation(monkeypatch):
    real_replay = apply_labels_to_text

    def reject_combination(text, labels):
        if labels == ("$REPLACE_Ako", "$REPLACE_Bukas"):
            raise UnsupportedEditLabel("synthetic overlapping edits")
        return real_replay(text, labels)

    monkeypatch.setattr(gec_module, "apply_labels_to_text", reject_combination)
    labels = ("$REPLACE_Ako", "$REPLACE_Bukas")

    effective, output, rejected = _sanitize_predicted_labels("ako bukas", labels)

    assert effective == ("$REPLACE_Ako", KEEP)
    assert output == "Ako bukas"
    assert [(item.token_index, item.predicted_label) for item in rejected] == [
        (1, "$REPLACE_Bukas")
    ]


def test_rejected_raw_gap_operation_also_rejects_its_suppressed_deletes(monkeypatch):
    real_replay = apply_labels_to_text
    gap_label = "$ADD_PUNC_PERIOD@gap:%20,"

    def reject_raw_gap(text, labels):
        if labels[0] == gap_label:
            raise UnsupportedEditLabel("synthetic raw-gap rejection")
        return real_replay(text, labels)

    monkeypatch.setattr(gec_module, "apply_labels_to_text", reject_raw_gap)
    labels = (gap_label, "$DELETE", KEEP)

    effective, output, rejected = _sanitize_predicted_labels("A    B C", labels)

    assert effective == (KEEP, KEEP, KEEP)
    assert output == "A    B C"
    assert [item.token_index for item in rejected] == [0, 1]


def test_strict_single_token_primitive_still_rejects_invalid_split():
    with pytest.raises(UnsupportedEditLabel, match="split the source token exactly"):
        _apply_single("nanaman", "$TRANSFORM_SPLIT_SPACE@pa%20rin")
