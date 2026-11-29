"""Independent confidence-margin, transition, and gold-tag exactness analysis.

All candidate-level associations are sentence-level because Stage 3 stores final
text, not aligned predicted tags.  The 8,199-row synthetic challenge remains a
tuning set.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
SWEEP = ROOT / "reports/normalizer_tuning/confidence_sweep"
DEFAULT_RESULTS = SWEEP / "post_colab_analysis/source_results/b4e272fc4355"
DEFAULT_PREPARED = ROOT / "reports/mock_defense_colab_eval_20261119/input/normalizer_outputs.parquet"
DEFAULT_CANDIDATES = SWEEP / "candidate_run_03/candidate_normalizer_inputs.parquet"
DEFAULT_DIAGNOSTICS = SWEEP / "candidate_run_03/confidence_attempt_diagnostics.csv"
DEFAULT_DIAGNOSTIC_MANIFEST = SWEEP / "candidate_run_03/candidate_normalizer_manifest.json"
DEFAULT_OLD_OUTPUTS = ROOT / "reports/normalizer_tuning/challenge_8199_tuning/bundle_contents/old_inference_outputs.parquet"
DEFAULT_OLD_MANIFEST = ROOT / "reports/normalizer_tuning/challenge_8199_tuning/bundle_contents/old_inference_manifest.json"
DEFAULT_OUT = SWEEP / "post_colab_analysis"

EXPECTED = {
    "prepared": "29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f",
    "candidate": "b4e272fc43553f8d2e8588f5979ad9919a66cf3bbf72c30b653ea626dea44ccb",
    "outputs": "9884d7ba9fd21f293cd8dcb5eb1dcd82351a472ddd92937c8ca61de5c4dc27cd",
    "checkpoint": "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449",
    "model_revision": "acb6b204dfb1afdd7476eae5da234cbcf8899846",
    "run_id": "stage3_train_v2_20261123T054508Z_6c3a645b",
    "old_output": "1db04d7a21a4b745dcb19a94944d2a4efd91b64562347088cf08326f98be0c54",
}
CANDIDATES = (
    "candidate_anchor_short_lt5_ed1",
    "candidate_confidence_weak",
    "candidate_confidence_moderate",
    "candidate_confidence_strong",
)
TRANSITIONS = ((CANDIDATES[0], CANDIDATES[1]), (CANDIDATES[1], CANDIDATES[2]), (CANDIDATES[2], CANDIDATES[3]))
NOISE = ("SLANG", "ABBREVIATION", "SPELLING_VARIATION")
TAG_FIELD = "expected_gec_tags_json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_parquet(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else ["status"]
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def margin_bucket(event: dict[str, Any]) -> str:
    count = int(event.get("candidate_count") or 0)
    if count == 0 or not event.get("best_candidate"):
        return "no_candidate"
    if count == 1:
        return "single_candidate"
    margin = event.get("dld_margin")
    if margin in (None, ""):
        return "missing_margin"
    value = int(margin)
    if value == 0:
        return "tie_margin_0"
    if value == 1:
        return "margin_1"
    if value == 2:
        return "margin_2"
    return "margin_3_plus"


def length_bin(value: Any) -> str:
    size = int(value or 0)
    if size <= 2:
        return "1-2"
    if size <= 4:
        return "3-4"
    if size <= 6:
        return "5-6"
    if size <= 9:
        return "7-9"
    return "10+"


def candidate_count_bin(event: dict[str, Any]) -> str:
    count = int(event.get("candidate_count") or 0)
    return "no_candidate" if count == 0 else "single_candidate" if count == 1 else "multiple_2" if count == 2 else "multiple_3_plus"


def exact_transition(before: bool, after: bool) -> str:
    if not before and after:
        return "incorrect_to_correct"
    if before and not after:
        return "correct_to_incorrect"
    return "unchanged_correct" if before else "unchanged_incorrect"


def exact_mcnemar_p(improved: int, regressed: int) -> float:
    discordant = improved + regressed
    if discordant == 0:
        return 1.0
    lower_tail = min(improved, regressed)
    return min(1.0, 2 * sum(math.comb(discordant, i) for i in range(lower_tail + 1)) / 2**discordant)


def holm_adjust(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def _canonical_scorer():
    import sys
    source = ROOT / "reports/normalizer_tuning/challenge_8199_tuning/bundle_contents"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from filly_gec.evaluation.edit_metrics import final_output_edit_counts
    return final_output_edit_counts


def load_and_validate(prepared_path: Path, candidate_path: Path, result_dir: Path,
                      old_outputs_path: Path, old_manifest_path: Path,
                      candidate_manifest_path: Path, diagnostics_path: Path) -> dict[str, Any]:
    output_path = result_dir / "candidate_gec_outputs.parquet"
    inference_manifest_path = result_dir / "candidate_gec_inference_manifest.json"
    candidates = read_parquet(candidate_path)
    predictions = read_parquet(output_path)
    prepared = read_parquet(prepared_path)
    old = read_parquet(old_outputs_path)
    manifest = json.loads(inference_manifest_path.read_text(encoding="utf-8"))
    old_manifest = json.loads(old_manifest_path.read_text(encoding="utf-8"))
    candidate_manifest = json.loads(candidate_manifest_path.read_text(encoding="utf-8"))
    hashes = {
        "prepared": sha256(prepared_path), "candidate": sha256(candidate_path),
        "outputs": sha256(output_path), "old_output": sha256(old_outputs_path),
    }
    for key in ("prepared", "candidate", "outputs", "old_output"):
        if hashes[key] != EXPECTED[key]:
            raise ValueError(f"{key} SHA-256 mismatch: {hashes[key]}")
    if len(prepared) != 8199 or len(candidates) != 32796 or len(predictions) != 32796 or len(old) != 8199:
        raise ValueError("prepared/candidate/result row counts do not match the frozen 8,199-row contract")
    for source_manifest, name in ((manifest, "result"), (old_manifest, "historical")):
        if source_manifest.get("checkpoint_sha256") != EXPECTED["checkpoint"]:
            raise ValueError(f"{name} checkpoint SHA mismatch")
        if source_manifest.get("selected_run_id", source_manifest.get("checkpoint_run_id")) != EXPECTED["run_id"]:
            raise ValueError(f"{name} selected Stage 3 run mismatch")
        if source_manifest.get("selected_epoch", source_manifest.get("checkpoint_epoch")) != 2:
            raise ValueError(f"{name} selected epoch mismatch")
    if manifest.get("status") != "CANDIDATE_INFERENCE_COMPLETE":
        # The actual released runner uses CANDIDATE_INFERENCE_COMPLETE; retain
        # an explicit guard so an incomplete archive cannot silently proceed.
        raise ValueError(f"candidate inference status is not complete: {manifest.get('status')}")
    if manifest.get("evaluation_label") != "PRELIMINARY_SYNTHETIC_TUNING":
        raise ValueError("candidate result is missing its tuning-set research label")
    if manifest.get("candidate_artifact_sha256") != EXPECTED["candidate"] or manifest.get("output_sha256") != hashes["outputs"]:
        raise ValueError("candidate result manifest artifact hash mismatch")
    if manifest.get("checkpoint_run_id") != EXPECTED["run_id"] or manifest.get("checkpoint_epoch") != 2:
        raise ValueError("candidate result checkpoint lineage mismatch")
    if manifest.get("model_revision") != EXPECTED["model_revision"] or manifest.get("normalizer_invoked") is not False:
        raise ValueError("candidate result model revision or normalizer-invocation status mismatch")
    if candidate_manifest.get("candidate_output_sha256") != EXPECTED["candidate"] or candidate_manifest.get("candidate_anchor_reproduction_mismatches") != 0:
        raise ValueError("frozen candidate manifest fails anchor/artifact provenance")
    diagnostic_record = candidate_manifest.get("output_files", {}).get("confidence_attempt_diagnostics.csv", {})
    if sha256(diagnostics_path) != diagnostic_record.get("sha256") or diagnostic_record.get("rows") != 873380:
        raise ValueError("frozen attempt-diagnostics file hash or row count mismatch")
    if old_manifest.get("output_sha256") != hashes["old_output"]:
        raise ValueError("historical output manifest hash mismatch")

    prepared_by_id = {row["sample_id"]: row for row in prepared}
    old_by_id = {row["sample_id"]: row for row in old}
    if len(prepared_by_id) != 8199 or len(old_by_id) != 8199 or set(prepared_by_id) != set(old_by_id):
        raise ValueError("historical and prepared sample IDs do not align")
    if len({(row["candidate_name"], row["sample_id"]) for row in predictions}) != 32796:
        raise ValueError("candidate output contains duplicate or missing candidate/sample keys")
    candidate_by_key = {(row["candidate_name"], row["sample_id"]): row for row in candidates}
    prediction_by_key = {(row["candidate_name"], row["sample_id"]): row for row in predictions}
    if set(candidate_by_key) != set(prediction_by_key):
        raise ValueError("frozen candidates and Stage 3 outputs have different candidate/sample keys")
    for key, row in prediction_by_key.items():
        src = prepared_by_id[key[1]]
        frozen = candidate_by_key[key]
        for field in ("canonical_test_row_id", "primary_noise_type", "non_normalized_input", "grammar_target"):
            if row.get(field) != src.get(field) or frozen.get(field) != src.get(field):
                raise ValueError(f"common-source field {field} differs for {key}")
        if row.get("candidate_normalizer_output") != frozen.get("candidate_normalizer_output"):
            raise ValueError(f"frozen normalizer output differs for {key}")
        for field, expected_value in (("checkpoint_sha256", EXPECTED["checkpoint"]), ("model_revision", EXPECTED["model_revision"]), ("selected_run_id", EXPECTED["run_id"]), ("selected_epoch", 2)):
            if row.get(field) != expected_value:
                raise ValueError(f"row-level {field} mismatch for {key}")
        if row.get("candidate_gec_error") or not isinstance(row.get("candidate_gec_output"), str):
            raise ValueError(f"failed or missing Stage 3 result for {key}")
    for sample_id, row in old_by_id.items():
        src = prepared_by_id[sample_id]
        if row.get("non_normalized_input") != src.get("non_normalized_input") or row.get("grammar_target") != src.get("grammar_target"):
            raise ValueError(f"historical baseline source/target mismatch for {sample_id}")
        if row.get("checkpoint_sha256") != EXPECTED["checkpoint"] or row.get("model_revision") != EXPECTED["model_revision"]:
            raise ValueError(f"historical baseline row provenance mismatch for {sample_id}")
    return {
        "prepared": prepared_by_id, "old": old_by_id,
        "candidates": candidate_by_key, "predictions": prediction_by_key,
        "manifest": manifest, "hashes": hashes,
    }


def margin_analysis(data: dict[str, Any], diagnostics_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    predictions = data["predictions"]
    scorer = _canonical_scorer()
    errors: dict[tuple[str, str], tuple[int, int, int, bool, str]] = {}
    for key, row in predictions.items():
        source, target, prediction = row["non_normalized_input"], row["grammar_target"], row["candidate_gec_output"]
        counts = scorer(source, target, prediction)
        e_after = sum(__import__("filly_gec.evaluation.edit_metrics", fromlist=["_final_output_edit_sets"])._final_output_edit_sets(prediction, target).values())
        e_before = counts["gold_edit_count"]
        outcome = "improved" if e_after < e_before else "deteriorated" if e_after > e_before else "unchanged"
        errors[key] = (counts["tp"], counts["fp"], counts["fn"], prediction == target, outcome)
    aggregate: dict[tuple[Any, ...], Counter[str]] = defaultdict(Counter)
    detailed: dict[tuple[Any, ...], Counter[str]] = defaultdict(Counter)
    sentence_sets: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    event_count = 0
    with diagnostics_path.open("r", encoding="utf-8-sig", newline="") as stream:
        for event in csv.DictReader(stream):
            event_count += 1
            candidate, sample_id = event["candidate_name"], event["sample_id"]
            key = (candidate, sample_id)
            if key not in predictions:
                raise ValueError(f"confidence event has no candidate result: {key}")
            pred = predictions[key]
            if event["primary_noise_type"] != pred["primary_noise_type"]:
                raise ValueError(f"confidence event noise label mismatch: {key}")
            bucket = margin_bucket(event)
            action = "accepted" if event.get("action") == "normalize" else "abstained" if event.get("decision_reason") == "confidence_margin" else "other_keep"
            tp, fp, fn, exact, outcome = errors[key]
            for noise in (event["primary_noise_type"], "OVERALL"):
                base = (candidate, noise, bucket, action)
                sentence_sets[base].add(sample_id)
                count = aggregate[base]
                count["attempts"] += 1
                count["accepted_automatic_corrections"] += action == "accepted"
                count["confidence_abstentions"] += action == "abstained"
                count[f"sentence_{outcome}_event_cooccurrences"] += 1
                count["sentence_exact_event_cooccurrences"] += exact
                detail_key = (*base, length_bin(event.get("token_length")), candidate_count_bin(event))
                dcount = detailed[detail_key]
                dcount["attempts"] += 1
                dcount[f"sentence_{outcome}_event_cooccurrences"] += 1
                dcount["accepted_automatic_corrections"] += action == "accepted"
                dcount["confidence_abstentions"] += action == "abstained"
    if event_count != 873380:
        raise ValueError(f"expected 873,380 confidence diagnostic events, found {event_count}")
    rows = []
    for key, values in sorted(aggregate.items()):
        candidate, noise, bucket, action = key
        rows.append({
            "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
            "candidate_name": candidate, "primary_noise_type": noise,
            "dld_margin_bucket": bucket, "action_group": action,
            "automatic_attempts": values["attempts"],
            "unique_sentence_support": len(sentence_sets[key]),
            "accepted_automatic_corrections": values["accepted_automatic_corrections"],
            "confidence_abstentions": values["confidence_abstentions"],
            "sentence_improved_event_cooccurrences": values["sentence_improved_event_cooccurrences"],
            "sentence_deteriorated_event_cooccurrences": values["sentence_deteriorated_event_cooccurrences"],
            "sentence_unchanged_event_cooccurrences": values["sentence_unchanged_event_cooccurrences"],
            "sentence_exact_event_cooccurrences": values["sentence_exact_event_cooccurrences"],
            "interpretation": "Sentence-level event co-occurrence only; multiple token events can share one sentence; no token-level causation is claimed.",
        })
    detailed_rows = []
    for key, values in sorted(detailed.items()):
        candidate, noise, bucket, action, length, candidate_pool = key
        detailed_rows.append({
            "candidate_name": candidate, "primary_noise_type": noise,
            "dld_margin_bucket": bucket, "action_group": action,
            "token_length_bin": length, "candidate_pool_size": candidate_pool,
            "automatic_attempts": values["attempts"],
            "accepted_automatic_corrections": values["accepted_automatic_corrections"],
            "confidence_abstentions": values["confidence_abstentions"],
            "sentence_improved_event_cooccurrences": values["sentence_improved_event_cooccurrences"],
            "sentence_deteriorated_event_cooccurrences": values["sentence_deteriorated_event_cooccurrences"],
        })
    return rows, detailed_rows


def transition_analysis(data: dict[str, Any], diagnostics_path: Path) -> list[dict[str, Any]]:
    rows_by_sample = data["prepared"]
    candidates = data["candidates"]
    predictions = data["predictions"]
    scorer = _canonical_scorer()
    edits = {}
    for key, row in predictions.items():
        counts = scorer(row["non_normalized_input"], row["grammar_target"], row["candidate_gec_output"])
        edits[key] = counts
    # Retain only tokens whose confidence decision changes between adjacent
    # variants, then associate them with final sentence outcomes.
    changed_tokens: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    with diagnostics_path.open("r", encoding="utf-8-sig", newline="") as stream:
        for event in csv.DictReader(stream):
            if event.get("decision_reason") != "confidence_margin":
                continue
            candidate, sample_id = event["candidate_name"], event["sample_id"]
            if candidate not in CANDIDATES[1:]:
                continue
            loose = CANDIDATES[CANDIDATES.index(candidate) - 1]
            # The lower-threshold branch has the same attempt without this
            # threshold's new abstention.
            if event["action"] != "keep":
                continue
            changed_tokens[(candidate, sample_id)].append(event | {"loose_candidate": loose})
    by_pair_sample: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for (strict, sample_id), events in changed_tokens.items():
        for event in events:
            by_pair_sample[(event["loose_candidate"], strict, sample_id)].append(event)

    out: list[dict[str, Any]] = []
    for loose, strict in TRANSITIONS:
        pair_rows: list[dict[str, Any]] = []
        for sample_id, source in rows_by_sample.items():
            lower = candidates[(loose, sample_id)]
            upper = candidates[(strict, sample_id)]
            if lower["candidate_normalizer_output"] == upper["candidate_normalizer_output"]:
                continue
            low_pred = predictions[(loose, sample_id)]["candidate_gec_output"]
            high_pred = predictions[(strict, sample_id)]["candidate_gec_output"]
            low_exact, high_exact = low_pred == source["grammar_target"], high_pred == source["grammar_target"]
            transition = exact_transition(low_exact, high_exact)
            low_edits, high_edits = edits[(loose, sample_id)], edits[(strict, sample_id)]
            pair_rows.append({
                "sample_id": sample_id, "primary_noise_type": source["primary_noise_type"],
                "normalized_input_changed": True, "gec_prediction_changed": low_pred != high_pred,
                "exact_transition": transition, "candidate_count_events": by_pair_sample.get((loose, strict, sample_id), []),
                "loose_tp": low_edits["tp"], "strict_tp": high_edits["tp"],
                "loose_fp": low_edits["fp"], "strict_fp": high_edits["fp"],
                "loose_fn": low_edits["fn"], "strict_fn": high_edits["fn"],
            })
        counts = Counter(row["exact_transition"] for row in pair_rows)
        out.append({
            "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
            "transition": f"{loose}_to_{strict}", "primary_noise_type": "OVERALL",
            "affected_rows_normalized_input_changed": len(pair_rows),
            "gec_predictions_changed": sum(row["gec_prediction_changed"] for row in pair_rows),
            **{name: counts[name] for name in ("incorrect_to_correct", "correct_to_incorrect", "unchanged_incorrect", "unchanged_correct")},
            "TP_removed_on_affected_rows": sum(r["loose_tp"] - r["strict_tp"] for r in pair_rows),
            "FP_removed_on_affected_rows": sum(r["loose_fp"] - r["strict_fp"] for r in pair_rows),
            "FN_added_on_affected_rows": sum(r["strict_fn"] - r["loose_fn"] for r in pair_rows),
            "interpretation": "Affected sentence rows only; signed removals/additions are loose-vs-strict deltas; negative FP/TP removed means the stricter branch gained that edit count, and negative FN added means it reduced FN. Exactness is sentence-level, not token attribution.",
        })
        for noise in NOISE:
            subset = [row for row in pair_rows if row["primary_noise_type"] == noise]
            bucket = Counter(row["exact_transition"] for row in subset)
            out.append({
                "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
                "transition": f"{loose}_to_{strict}", "primary_noise_type": noise,
                "affected_rows_normalized_input_changed": len(subset),
                "gec_predictions_changed": sum(row["gec_prediction_changed"] for row in subset),
                **{name: bucket[name] for name in ("incorrect_to_correct", "correct_to_incorrect", "unchanged_incorrect", "unchanged_correct")},
                "TP_removed_on_affected_rows": sum(r["loose_tp"] - r["strict_tp"] for r in subset),
                "FP_removed_on_affected_rows": sum(r["loose_fp"] - r["strict_fp"] for r in subset),
                "FN_added_on_affected_rows": sum(r["strict_fn"] - r["loose_fn"] for r in subset),
                "interpretation": "Affected sentence rows only; signed removals/additions are loose-vs-strict deltas; negative FP/TP removed means the stricter branch gained that edit count, and negative FN added means it reduced FN. Exactness is sentence-level, not token attribution.",
            })
        # Feature incidence among rows changed by an abstention. Rows can
        # co-occur with several events and so are explicitly marked as such.
        feature_groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in pair_rows:
            for event in by_pair_sample.get((loose, strict, row["sample_id"]), []):
                feature_groups[(event.get("primary_noise_type", row["primary_noise_type"]), margin_bucket(event), length_bin(event.get("token_length")), candidate_count_bin(event))].append(row)
        for (noise, margin, length, candidate_pool), subset in sorted(feature_groups.items()):
            unique = {row["sample_id"]: row for row in subset}
            bucket = Counter(row["exact_transition"] for row in unique.values())
            out.append({
                "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
                "transition": f"{loose}_to_{strict}", "primary_noise_type": noise,
                "margin_group": margin, "token_length_bin": length, "candidate_pool_size": candidate_pool,
                "affected_rows_normalized_input_changed": len(unique),
                "gec_predictions_changed": sum(row["gec_prediction_changed"] for row in unique.values()),
                **{name: bucket[name] for name in ("incorrect_to_correct", "correct_to_incorrect", "unchanged_incorrect", "unchanged_correct")},
                "TP_removed_on_affected_rows": sum(r["loose_tp"] - r["strict_tp"] for r in unique.values()),
                "FP_removed_on_affected_rows": sum(r["loose_fp"] - r["strict_fp"] for r in unique.values()),
                "FN_added_on_affected_rows": sum(r["strict_fn"] - r["loose_fn"] for r in unique.values()),
                "interpretation": "Sentence-event co-occurrence; a sample with multiple newly abstained tokens may appear in multiple feature strata. Signed deltas: negative FP/TP removed means a stricter-branch increase, and negative FN added means a stricter-branch FN reduction.",
            })
    return out


def per_tag_analysis(data: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prepared, old, predictions = data["prepared"], data["old"], data["predictions"]
    conditions = {
        "GEC-only": lambda sample: old[sample]["non_normalized_gec_output"],
        "Old Norm": lambda sample: old[sample]["normalized_gec_output"],
        "Anchor": lambda sample: predictions[(CANDIDATES[0], sample)]["candidate_gec_output"],
        "Weak": lambda sample: predictions[(CANDIDATES[1], sample)]["candidate_gec_output"],
        "Moderate": lambda sample: predictions[(CANDIDATES[2], sample)]["candidate_gec_output"],
        "Strong": lambda sample: predictions[(CANDIDATES[3], sample)]["candidate_gec_output"],
    }
    tag_rows: dict[str, list[str]] = defaultdict(list)
    for sample_id, row in prepared.items():
        tags = json.loads(row[TAG_FIELD]) if isinstance(row[TAG_FIELD], str) else row[TAG_FIELD]
        if not isinstance(tags, list) or any(not isinstance(tag, str) or not tag for tag in tags):
            raise ValueError(f"invalid expected GEC tags for {sample_id}")
        if len(tags) != len(set(tags)):
            raise ValueError(f"duplicate expected GEC tags for {sample_id}")
        for tag in set(tags):
            tag_rows[tag].append(sample_id)
    metrics = []
    for tag, sample_ids in sorted(tag_rows.items()):
        row = {"evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING", "tag": tag, "support": len(sample_ids), "multi_tag_rows_included_per_tag": True}
        for condition, get_prediction in conditions.items():
            exact_count = sum(get_prediction(sample) == prepared[sample]["grammar_target"] for sample in sample_ids)
            row[f"{condition.lower().replace('-', '_').replace(' ', '_')}_exact_count"] = exact_count
            row[f"{condition.lower().replace('-', '_').replace(' ', '_')}_exact_rate"] = exact_count / len(sample_ids) if sample_ids else None
        row["strong_minus_anchor_exact_pp"] = (row["strong_exact_rate"] - row["anchor_exact_rate"]) * 100
        row["strong_minus_gec_only_exact_pp"] = (row["strong_exact_rate"] - row["gec_only_exact_rate"]) * 100
        row["interpretation"] = "Gold-tag incidence and sentence exactness only; aligned predicted operation tags are unavailable."
        metrics.append(row)
    tests = []
    for tag, sample_ids in sorted(tag_rows.items()):
        if len(sample_ids) < 30:
            continue
        comparisons = (("Strong_vs_Anchor", "Strong", "Anchor"), ("Strong_vs_GEC_only", "Strong", "GEC-only"))
        for comparison, left, right in comparisons:
            left_prediction, right_prediction = conditions[left], conditions[right]
            left_only = sum(left_prediction(sample) == prepared[sample]["grammar_target"] and right_prediction(sample) != prepared[sample]["grammar_target"] for sample in sample_ids)
            right_only = sum(right_prediction(sample) == prepared[sample]["grammar_target"] and left_prediction(sample) != prepared[sample]["grammar_target"] for sample in sample_ids)
            tests.append({
                "tag": tag, "support": len(sample_ids), "comparison": comparison,
                "strong_only_exact": left_only, "comparison_only_exact": right_only,
                "ties_excluded": len(sample_ids) - left_only - right_only,
                "raw_p_value": exact_mcnemar_p(left_only, right_only),
                "test": "two-sided exact McNemar/binomial test on paired sentence-exact outcomes",
            })
    adjusted = holm_adjust([row["raw_p_value"] for row in tests])
    for row, pvalue in zip(tests, adjusted):
        row["holm_adjusted_p_value"] = pvalue
        row["alpha"] = 0.05
        row["significant_after_holm"] = pvalue < 0.05
    return metrics, tests


def _write_reports(out: Path, margin_rows: list[dict[str, Any]], margin_detail: list[dict[str, Any]],
                   transition_rows: list[dict[str, Any]], tag_metrics: list[dict[str, Any]], tag_tests: list[dict[str, Any]],
                   *, overwrite: bool = False) -> None:
    filenames = ("confidence_margin_outcomes.csv", "confidence_margin_outcomes.md", "confidence_margin_length_candidate_detail.csv",
                 "confidence_transition_analysis.csv", "confidence_transition_analysis.md", "confidence_per_tag_exact.csv", "confidence_per_tag_exact.md",
                 "confidence_per_tag_exact_mcnemar_holm.csv")
    existing = [out / name for name in filenames if (out / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"refusing to overwrite detailed-analysis outputs: {existing}")
    for path in existing:
        path.unlink()
    write_csv(out / "confidence_margin_outcomes.csv", margin_rows)
    write_csv(out / "confidence_margin_length_candidate_detail.csv", margin_detail)
    write_csv(out / "confidence_transition_analysis.csv", transition_rows)
    write_csv(out / "confidence_per_tag_exact.csv", tag_metrics)
    write_csv(out / "confidence_per_tag_exact_mcnemar_holm.csv", tag_tests)
    md = [
        "# Confidence-margin sentence outcomes", "",
        "All results are `PRELIMINARY_SYNTHETIC_TUNING`. Groups combine automatic token attempts with sentence-level Stage 3 outcomes. A sentence with multiple attempts contributes multiple event co-occurrences; these are associations and do not establish token-level causation.", "",
        "Margin groups distinguish zero viable candidates, one viable candidate with no runner-up, tied best candidates, and positive DLD gaps. A positive gap means the runner-up DLD minus best DLD.", "",
        "| Candidate | Noise type | DLD group | Event action | Attempts | Unique sentence support | Accepted | Confidence abstentions | Improved sentence events | Deteriorated sentence events |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in margin_rows:
        md.append(f"| {r['candidate_name']} | {r['primary_noise_type']} | {r['dld_margin_bucket']} | {r['action_group']} | {r['automatic_attempts']} | {r['unique_sentence_support']} | {r['accepted_automatic_corrections']} | {r['confidence_abstentions']} | {r['sentence_improved_event_cooccurrences']} | {r['sentence_deteriorated_event_cooccurrences']} |")
    (out / "confidence_margin_outcomes.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    tm = ["# Confidence threshold sentence transitions", "", "`PRELIMINARY_SYNTHETIC_TUNING`; only rows whose frozen normalized input differs across adjacent thresholds are counted. Exact-transition labels compare final Stage 3 sentences. TP/FP/FN deltas use the canonical source-to-target edit scorer on affected rows only. `TP removed` and `FP removed` are loose count minus strict count; negative values mean the stricter candidate gained TP/FP. `FN added` is strict count minus loose count; a negative value means stricter confidence reduced FN.", "", "| Transition | Noise type | Affected rows | GEC outputs changed | Incorrect→correct | Correct→incorrect | Unchanged incorrect | Unchanged correct | TP removed | FP removed | FN added |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in transition_rows:
        if r.get("margin_group"):
            continue
        tm.append(f"| {r['transition']} | {r['primary_noise_type']} | {r['affected_rows_normalized_input_changed']} | {r['gec_predictions_changed']} | {r['incorrect_to_correct']} | {r['correct_to_incorrect']} | {r['unchanged_incorrect']} | {r['unchanged_correct']} | {r['TP_removed_on_affected_rows']} | {r['FP_removed_on_affected_rows']} | {r['FN_added_on_affected_rows']} |")
    (out / "confidence_transition_analysis.md").write_text("\n".join(tm) + "\n", encoding="utf-8")
    pm = ["# Gold-tag sentence exactness", "", "`PRELIMINARY_SYNTHETIC_TUNING`. A multi-tag sample contributes once to each gold-tag incidence group. This is sentence exactness conditioned on gold-tag presence, not per-tag operation precision/recall/F0.5: predictions contain final text without aligned predicted tags. Exact McNemar tests compare paired sentence-exact outcomes for support ≥30; Holm correction covers all reported eligible tag-comparison tests.", "", "| Gold tag | Support | GEC-only | Old norm | Anchor | Weak | Moderate | Strong | Strong−Anchor (pp) | Strong−GEC-only (pp) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in tag_metrics:
        pct = lambda cond: f"{r[cond + '_exact_count']}/{r['support']} ({100*r[cond + '_exact_rate']:.2f}%)"
        pm.append(f"| {r['tag']} | {r['support']} | {pct('gec_only')} | {pct('old_norm')} | {pct('anchor')} | {pct('weak')} | {pct('moderate')} | {pct('strong')} | {r['strong_minus_anchor_exact_pp']:+.2f} | {r['strong_minus_gec_only_exact_pp']:+.2f} |")
    (out / "confidence_per_tag_exact.md").write_text("\n".join(pm) + "\n", encoding="utf-8")


def analyze(prepared_path: Path = DEFAULT_PREPARED, candidate_path: Path = DEFAULT_CANDIDATES,
            result_dir: Path = DEFAULT_RESULTS, diagnostics_path: Path = DEFAULT_DIAGNOSTICS,
            candidate_manifest_path: Path = DEFAULT_DIAGNOSTIC_MANIFEST,
            old_outputs_path: Path = DEFAULT_OLD_OUTPUTS, old_manifest_path: Path = DEFAULT_OLD_MANIFEST,
            out_dir: Path = DEFAULT_OUT, overwrite_own_outputs: bool = False) -> dict[str, Any]:
    data = load_and_validate(prepared_path, candidate_path, result_dir, old_outputs_path, old_manifest_path,
                             candidate_manifest_path, diagnostics_path)
    margin_rows, margin_detail = margin_analysis(data, diagnostics_path)
    transition_rows = transition_analysis(data, diagnostics_path)
    tag_metrics, tag_tests = per_tag_analysis(data)
    _write_reports(out_dir, margin_rows, margin_detail, transition_rows, tag_metrics, tag_tests,
                   overwrite=overwrite_own_outputs)
    return {"status": "DETAIL_ANALYSIS_COMPLETE", "margin_rows": len(margin_rows), "transition_rows": len(transition_rows),
            "gold_tag_groups": len(tag_metrics), "eligible_tag_tests": len(tag_tests), "source_hashes": data["hashes"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--diagnostics", type=Path, default=DEFAULT_DIAGNOSTICS)
    parser.add_argument("--candidate-manifest", type=Path, default=DEFAULT_DIAGNOSTIC_MANIFEST)
    parser.add_argument("--old-outputs", type=Path, default=DEFAULT_OLD_OUTPUTS)
    parser.add_argument("--old-manifest", type=Path, default=DEFAULT_OLD_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--overwrite-own-outputs", action="store_true", help="replace only this script's eight report files")
    args = parser.parse_args()
    print(json.dumps(analyze(args.prepared, args.candidates, args.results, args.diagnostics,
                             args.candidate_manifest, args.old_outputs, args.old_manifest, args.out_dir,
                             args.overwrite_own_outputs), indent=2))


if __name__ == "__main__":
    main()
