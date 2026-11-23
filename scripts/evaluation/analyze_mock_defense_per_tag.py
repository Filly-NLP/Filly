"""Validate and score preliminary synthetic mock-defense outcomes by gold tag.

The inference artifact contains final text, not the native tagger's predicted
labels. This module therefore reports sentence exactness by frozen challenge
category and gold-tag incidence. It deliberately does not call those values
per-tag edit precision/recall/F0.5.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROWS = 8199
PREPARED_SHA256 = "29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f"
CHALLENGE_SHA256 = "c9b984f0e986907a6dc0c993a75bc28a2f63238a18d2fcae68416ffc8330ce91"
MODEL = {
    "run_id": "stage3_train_v2_20261123T054508Z_6c3a645b",
    "selected_epoch": 2,
    "checkpoint_sha256": "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449",
    "label_vocab_size": 1916,
    "label_vocab_sha256": "bdd25157621dbefc05b1f312c297222f0a5291bf913f5139927b74e466f7e747",
    "model_revision": "acb6b204dfb1afdd7476eae5da234cbcf8899846",
}
CATEGORY_COUNTS = {"SLANG": 2733, "ABBREVIATION": 2733, "SPELLING_VARIATION": 2733}
TAG_FIELD = "expected_gec_tags_json"
SUPPORT_MINIMUM = 30
ALPHA = 0.05


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_tags(value: Any, sample_id: str) -> list[str]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid {TAG_FIELD} JSON for {sample_id}") from exc
    if not isinstance(value, list) or any(not isinstance(tag, str) or not tag for tag in value):
        raise ValueError(f"{TAG_FIELD} must be a string array for {sample_id}")
    if len(set(value)) != len(value):
        raise ValueError(f"duplicate gold tags in {TAG_FIELD} for {sample_id}")
    return value


def validate_challenge_rows(rows: list[dict[str, Any]], input_sha256: str) -> dict[str, Any]:
    if input_sha256 != PREPARED_SHA256:
        raise ValueError(f"prepared input SHA mismatch: expected {PREPARED_SHA256}, found {input_sha256}")
    if len(rows) != ROWS:
        raise ValueError(f"expected {ROWS} prepared rows, found {len(rows)}")
    required = {
        "sample_id", "canonical_test_row_id", "primary_noise_type", "non_normalized_input",
        "normalizer_output", "normalized_reference", "grammar_target", TAG_FIELD,
        "parent_geg_tag", "parent_correction_tags_json", "gold_gec_edits_json",
        "normalized_gec_input", "non_normalized_gec_input",
    }
    missing = required.difference(rows[0] if rows else ())
    if missing:
        raise ValueError("prepared input is missing columns: " + ", ".join(sorted(missing)))
    ids = [row.get("sample_id") for row in rows]
    parents = [row.get("canonical_test_row_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != ROWS:
        raise ValueError("sample_id values must be present and unique")
    if any(not isinstance(value, str) or not value for value in parents) or len(set(parents)) != ROWS:
        raise ValueError("canonical_test_row_id values must be present and unique")
    categories = Counter(row.get("primary_noise_type") for row in rows)
    if dict(categories) != CATEGORY_COUNTS:
        raise ValueError(f"frozen category counts differ: {dict(categories)}")
    supports: Counter[str] = Counter()
    multi = 0
    missing_tags = 0
    for row in rows:
        for field in ("non_normalized_input", "normalizer_output", "normalized_reference", "grammar_target"):
            if not isinstance(row.get(field), str):
                raise ValueError(f"{field} must be text for {row['sample_id']}")
        if row["normalized_gec_input"] != row["normalizer_output"]:
            raise ValueError(f"normalized_gec_input differs from stored normalizer_output for {row['sample_id']}")
        if row["non_normalized_gec_input"] != row["non_normalized_input"]:
            raise ValueError(f"non_normalized_gec_input differs from non_normalized_input for {row['sample_id']}")
        tags = _json_tags(row.get(TAG_FIELD), row["sample_id"])
        missing_tags += not bool(tags)
        multi += len(tags) > 1
        supports.update(tags)
    if missing_tags:
        raise ValueError(f"{missing_tags} rows have no {TAG_FIELD} tag")
    return {
        "status": "FROZEN_INPUT_VALID",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_ONLY",
        "rows": len(rows),
        "prepared_input_sha256": input_sha256,
        "frozen_challenge_sha256": CHALLENGE_SHA256,
        "category_counts": dict(sorted(categories.items())),
        "unique_sample_ids": len(set(ids)),
        "unique_canonical_parents": len(set(parents)),
        "condition_pairing": "one prepared row yields both NORMALIZED_GEC and NON_NORMALIZED_GEC outputs keyed by sample_id",
        "condition_a_input_field": "normalizer_output",
        "condition_b_input_field": "non_normalized_input",
        "scoring_reference_field": "grammar_target",
        "normalizer_reference_only_field": "normalized_reference",
        "exact_gold_tag_field": TAG_FIELD,
        "unique_exact_gold_tags": len(supports),
        "missing_exact_gold_tag_rows": missing_tags,
        "multi_tag_rows": multi,
        "gold_tag_support": dict(sorted(supports.items())),
        "true_model_emitted_tag_labels_available": False,
        "true_per_tag_edit_precision_recall_f05_supported": False,
        "reason": "Inference stores final corrected strings only; tag-specific native predicted_labels are absent. Canonical final-text edit scoring extracts tagless operation multisets.",
    }


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required to read the prepared and inference Parquet files") from exc
    return pq.read_table(path).to_pylist()


def validate_file(path: Path) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = sha256_file(path)
    rows = _read_parquet(path)
    return rows, digest, validate_challenge_rows(rows, digest)


def _verify_manifest(manifest: dict[str, Any], inference_path: Path, inference_rows: list[dict[str, Any]], input_hash: str) -> None:
    expected = {
        "evaluation_label": "PRELIMINARY_SYNTHETIC_ONLY",
        "selected_run_id": MODEL["run_id"],
        "selected_epoch": MODEL["selected_epoch"],
        "checkpoint_sha256": MODEL["checkpoint_sha256"],
        "label_vocab_size": MODEL["label_vocab_size"],
        "label_vocab_sha256": MODEL["label_vocab_sha256"],
        "model_revision": MODEL["model_revision"],
        "source_dataset_sha256": CHALLENGE_SHA256,
        "prepared_input_sha256": input_hash,
        "rows": ROWS,
        "output_rows": ROWS,
        "output_sha256": sha256_file(inference_path),
        "status": "INFERENCE_COMPLETE",
        "failed_sentence_forms": 0,
    }
    mismatches = [f"{key}: expected {value!r}, found {manifest.get(key)!r}"
                  for key, value in expected.items() if manifest.get(key) != value]
    if mismatches:
        raise ValueError("inference manifest does not attest this Stage 3 inference: " + "; ".join(mismatches))
    if len(inference_rows) != ROWS:
        raise ValueError(f"inference output must contain {ROWS} rows; found {len(inference_rows)}")


def validate_inference_rows(challenge: list[dict[str, Any]], inference: list[dict[str, Any]], manifest: dict[str, Any], inference_path: Path, input_hash: str) -> dict[str, dict[str, Any]]:
    _verify_manifest(manifest, inference_path, inference, input_hash)
    by_id: dict[str, dict[str, Any]] = {}
    for row in inference:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or sample_id in by_id:
            raise ValueError("inference output has a missing or duplicate sample_id")
        by_id[sample_id] = row
    challenge_ids = {row["sample_id"] for row in challenge}
    if set(by_id) != challenge_ids:
        raise ValueError("inference sample_id set differs from frozen challenge")
    for expected in challenge:
        actual = by_id[expected["sample_id"]]
        for column in ("canonical_test_row_id", "primary_noise_type", "non_normalized_input", "normalizer_output", "normalized_reference", "grammar_target", TAG_FIELD, "normalized_gec_input", "non_normalized_gec_input"):
            if actual.get(column) != expected.get(column):
                raise ValueError(f"inference row changed frozen field {column} for {expected['sample_id']}")
        if actual.get("checkpoint_sha256") != MODEL["checkpoint_sha256"] or actual.get("input_sha256") != input_hash:
            raise ValueError(f"row-level provenance mismatch for {expected['sample_id']}")
        if actual.get("condition_pairing") != ["NORMALIZED_GEC", "NON_NORMALIZED_GEC"]:
            raise ValueError(f"condition pairing mismatch for {expected['sample_id']}")
        for condition in ("normalized_gec", "non_normalized_gec"):
            if actual.get(f"{condition}_error"):
                raise ValueError(f"failed {condition} inference for {expected['sample_id']}")
            if not isinstance(actual.get(f"{condition}_output"), str):
                raise ValueError(f"missing {condition}_output for {expected['sample_id']}")
    return by_id


def _exact_pvalue(improved: int, regressed: int) -> float:
    n = improved + regressed
    if n == 0:
        return 1.0
    tail = min(improved, regressed)
    probability = 2.0 * sum(math.comb(n, k) for k in range(tail + 1)) / (2 ** n)
    return min(1.0, probability)


def _holm(pvalues: list[float]) -> list[float]:
    if not pvalues:
        return []
    order = sorted(range(len(pvalues)), key=lambda index: pvalues[index])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    n = len(pvalues)
    for rank, index in enumerate(order):
        running = max(running, (n - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def _support_tier(n: int) -> str:
    if n < 10:
        return "very_low_descriptive_only"
    if n < SUPPORT_MINIMUM:
        return "low_descriptive_only"
    if n < 100:
        return "moderate"
    return "stronger_descriptive_support"


def _groups(rows: list[dict[str, Any]], output_by_id: dict[str, dict[str, Any]], group_field: str) -> dict[str, list[tuple[bool, bool]]]:
    groups: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for challenge in rows:
        inference = output_by_id[challenge["sample_id"]]
        normalized = inference["normalized_gec_output"] == challenge["grammar_target"]
        raw = inference["non_normalized_gec_output"] == challenge["grammar_target"]
        if group_field == "primary_noise_type":
            keys = [challenge[group_field]]
        elif group_field == "__overall__":
            keys = ["OVERALL"]
        else:
            keys = _json_tags(challenge.get(group_field), challenge["sample_id"])
        for key in set(keys):
            groups[key].append((normalized, raw))
    return groups


def score_groups(rows: list[dict[str, Any]], output_by_id: dict[str, dict[str, Any]], group_field: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups = _groups(rows, output_by_id, group_field)
    metrics = []
    statistics = []
    for name, outcomes in sorted(groups.items()):
        norm_ok = sum(a for a, _ in outcomes)
        raw_ok = sum(b for _, b in outcomes)
        improved = sum(a and not b for a, b in outcomes)
        regressed = sum(not a and b for a, b in outcomes)
        n = len(outcomes)
        delta = 100.0 * (norm_ok - raw_ok) / n if n else None
        metrics.append({
            "group_field": group_field,
            "tag_or_category": name,
            "examples_support": n,
            "normalized_gec_exact_count": norm_ok,
            "normalized_gec_exact_rate_percent": 100.0 * norm_ok / n if n else None,
            "non_normalized_gec_exact_count": raw_ok,
            "non_normalized_gec_exact_rate_percent": 100.0 * raw_ok / n if n else None,
            "delta_normalized_minus_non_normalized_percentage_points": delta,
            "paired_improved_normalized": improved,
            "paired_regressed_normalized": regressed,
            "paired_tied": n - improved - regressed,
            "support_tier": _support_tier(n),
            "multi_tag_rows_are_member_of_each_tag": group_field == TAG_FIELD,
        })
        if group_field != TAG_FIELD or n < SUPPORT_MINIMUM:
            continue
        statistics.append({
            "tag": name,
            "support": n,
            "normalized_only_exact": improved,
            "raw_only_exact": regressed,
            "ties_excluded_from_mcnemar": n - improved - regressed,
            "test": "exact two-sided McNemar/binomial test on discordant paired sentence-exact outcomes",
            "minimum_support": SUPPORT_MINIMUM,
            "raw_p_value": _exact_pvalue(improved, regressed),
        })
    p_adjusted = _holm([row["raw_p_value"] for row in statistics])
    for row, adjusted in zip(statistics, p_adjusted):
        row["holm_adjusted_p_value"] = adjusted
        row["alpha"] = ALPHA
        row["statistically_significant_after_holm"] = adjusted < ALPHA
    return metrics, statistics


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["record_status"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        if rows:
            writer.writerows(rows)
        else:
            writer.writerow({"record_status": "NO_ELIGIBLE_ROWS"})


def score(prepared_rows: list[dict[str, Any]], prepared_hash: str, inference_path: Path, manifest_path: Path, output_dir: Path) -> dict[str, Any]:
    validation = validate_challenge_rows(prepared_rows, prepared_hash)
    inference = _read_parquet(inference_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_by_id = validate_inference_rows(prepared_rows, inference, manifest, inference_path, prepared_hash)
    categories, _ = score_groups(prepared_rows, output_by_id, "primary_noise_type")
    overall_rows, _ = score_groups(prepared_rows, output_by_id, "__overall__")
    categories.extend(overall_rows)
    tags, stats = score_groups(prepared_rows, output_by_id, TAG_FIELD)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "mock_defense_tag_category_exact_metrics.csv", categories)
    _write_csv(output_dir / "mock_defense_per_tag_exact_metrics.csv", tags)
    _write_csv(output_dir / "mock_defense_per_tag_paired_stats.csv", stats)
    overall = overall_rows[0] if overall_rows else None
    eligible_tags = [row for row in tags if row["examples_support"] >= SUPPORT_MINIMUM]
    top_improved = sorted((row for row in eligible_tags if row["delta_normalized_minus_non_normalized_percentage_points"] > 0), key=lambda row: -row["delta_normalized_minus_non_normalized_percentage_points"])[:5]
    regressions = sorted((row for row in eligible_tags if row["delta_normalized_minus_non_normalized_percentage_points"] < 0), key=lambda row: row["delta_normalized_minus_non_normalized_percentage_points"])[:5]
    minimal_change = sorted(eligible_tags, key=lambda row: abs(row["delta_normalized_minus_non_normalized_percentage_points"]))[:5]
    summary = {
        "evaluation_label": "PRELIMINARY_SYNTHETIC_ONLY",
        "status": "SCORED_SENTENCE_EXACT_BY_GOLD_TAG_AND_CATEGORY",
        "challenge_rows": validation["rows"],
        "challenge_sha256": validation["frozen_challenge_sha256"],
        "prepared_input_sha256": prepared_hash,
        "inference_output_sha256": sha256_file(inference_path),
        "model": MODEL,
        "tag_field": TAG_FIELD,
        "unique_exact_gold_tags": validation["unique_exact_gold_tags"],
        "multi_tag_rows": validation["multi_tag_rows"],
        "tag_membership_policy": "A multi-tag row contributes once to each listed exact-tag incidence group; support is examples containing that tag.",
        "outcome": "exact corrected sentence equals grammar_target",
        "overall_paired_result": overall,
        "minimum_support_for_top_or_regression_highlights": SUPPORT_MINIMUM,
        "low_support_tag_group_count": sum(row["examples_support"] < SUPPORT_MINIMUM for row in tags),
        "top_improved_tags": top_improved,
        "minimal_change_tags": minimal_change,
        "largest_regression_tags": regressions,
        "normalized_condition": "NORMALIZED_GEC: GEC input is stored normalizer_output",
        "comparison_condition": "NON_NORMALIZED_GEC: GEC input is non_normalized_input",
        "normalized_reference_role": "reference/scoring only; never model input",
        "true_per_tag_edit_precision_recall_f05": "NOT_AVAILABLE: outputs contain final strings but no predicted native tag labels",
        "paired_test": f"Exact McNemar test for exact-tag groups with support >= {SUPPORT_MINIMUM}; ties excluded from discordant test count.",
        "multiple_comparison_correction": "Holm step-down across eligible exact-tag tests.",
        "category_stats": categories,
        "scored_tag_groups": len(tags),
        "eligible_tag_tests": len(stats),
    }
    (output_dir / "mock_defense_per_tag_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_summary_md(output_dir / "mock_defense_per_tag_summary.md", summary, categories, tags, stats)
    return summary


def _write_summary_md(path: Path, summary: dict[str, Any], categories: list[dict[str, Any]], tags: list[dict[str, Any]], stats: list[dict[str, Any]]) -> None:
    lines = [
        "# Preliminary synthetic-only mock-defense category/tag outcomes",
        "",
        "This report describes the frozen synthetic challenge only. It is not final TEST_v2.",
        "",
        "Condition A is **Normalizer → GEC** using the stored `normalizer_output`. Condition B is **GEC without normalization** using `non_normalized_input`. `normalized_reference` is scoring/reference-only.",
        "",
        "The outcome here is sentence exactness against `grammar_target`; it is not token-level edit-tag precision, recall, or F0.5. Inference stores final text but not predicted native tag labels.",
    ]
    overall = summary.get("overall_paired_result")
    lines.extend(["", "## Overall paired result", ""])
    if overall:
        lines.append(f"Support {overall['examples_support']}: Normalizer → GEC exact {overall['normalized_gec_exact_count']}/{overall['examples_support']} ({overall['normalized_gec_exact_rate_percent']:.2f}%); GEC without normalization {overall['non_normalized_gec_exact_count']}/{overall['examples_support']} ({overall['non_normalized_gec_exact_rate_percent']:.2f}%); paired delta {overall['delta_normalized_minus_non_normalized_percentage_points']:+.2f} percentage points. Discordant pairs improved/regressed/tied: {overall['paired_improved_normalized']}/{overall['paired_regressed_normalized']}/{overall['paired_tied']}.")
    else:
        lines.append("No scored rows were available.")
    lines.extend(["", "## By synthetic noise category", "", "| Category | Support | Normalizer → GEC exact | GEC without normalization exact | Delta (pp) |", "|---|---:|---:|---:|---:|"])
    for row in categories:
        if row["tag_or_category"] == "OVERALL":
            continue
        lines.append(f"| {row['tag_or_category']} | {row['examples_support']} | {row['normalized_gec_exact_rate_percent']:.2f}% | {row['non_normalized_gec_exact_rate_percent']:.2f}% | {row['delta_normalized_minus_non_normalized_percentage_points']:+.2f} |")
    lines.extend(["", "## Exact gold-tag incidence groups", "", f"The frozen field `{TAG_FIELD}` has {summary['unique_exact_gold_tags']} unique labels. Multi-tag examples are counted once in each listed tag group, so group supports overlap. Groups under {SUPPORT_MINIMUM} examples are descriptive only.", "", "| Tag | Support | Norm → GEC exact | Raw → GEC exact | Delta (pp) | Support tier |", "|---|---:|---:|---:|---:|---|"])
    for row in sorted(tags, key=lambda item: (-item["examples_support"], item["tag_or_category"])):
        lines.append(f"| `{row['tag_or_category']}` | {row['examples_support']} | {row['normalized_gec_exact_rate_percent']:.2f}% | {row['non_normalized_gec_exact_rate_percent']:.2f}% | {row['delta_normalized_minus_non_normalized_percentage_points']:+.2f} | {row['support_tier']} |")
    sig = [r for r in stats if r["statistically_significant_after_holm"]]
    def listed(rows: list[dict[str, Any]]) -> str:
        return ", ".join(f"`{r['tag_or_category']}` ({r['delta_normalized_minus_non_normalized_percentage_points']:+.2f} pp; n={r['examples_support']})" for r in rows) if rows else "none with adequate support; empty subsets have no result"
    lines.extend(["", "## Defense interpretation", "", f"Top improvements with support ≥{SUPPORT_MINIMUM}: {listed(summary['top_improved_tags'])}.", f"Minimal absolute changes with support ≥{SUPPORT_MINIMUM}: {listed(summary['minimal_change_tags'])}.", f"Largest regressions with support ≥{SUPPORT_MINIMUM}: {listed(summary['largest_regression_tags'])}.", f"Low-support exact-tag groups (<{SUPPORT_MINIMUM} examples): {summary['low_support_tag_group_count']} of {len(tags)}; these are descriptive only.", "", "## Paired statistical comparison", "", f"Eligible exact-tag groups use two-sided exact McNemar tests with minimum support {SUPPORT_MINIMUM}; ties do not contribute to the discordant-pair test. Holm correction is applied across {len(stats)} eligible tag tests. {len(sig)} tags meet adjusted p < {ALPHA}.", "", "Statistically supported tags: " + (", ".join(f"`{r['tag']}` (adjusted p={r['holm_adjusted_p_value']:.4g})" for r in sig) if sig else "none"), "", "## Limits", "", "These synthetic category/tag group results do not establish performance on naturally occurring Filipino text. No edit-level per-tag P/R/F0.5 is reported because final corrected strings do not preserve the model's predicted tag labels. Final TEST_v2 remains separate.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    default_input = root / "reports/mock_defense_colab_eval_20261119/input/normalizer_outputs.parquet"
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    validate_parser = sub.add_parser("validate", help="validate the frozen challenge before inference")
    validate_parser.add_argument("--input", type=Path, default=default_input)
    score_parser = sub.add_parser("score", help="score completed Stage 3 inference by tag/category")
    score_parser.add_argument("--input", type=Path, default=default_input)
    score_parser.add_argument("--inference", type=Path, required=True)
    score_parser.add_argument("--manifest", type=Path, required=True)
    score_parser.add_argument("--output-dir", type=Path, default=root / "reports/mock_defense_colab_eval_20261119")
    args = parser.parse_args()
    rows, digest, report = validate_file(args.input)
    if args.command == "validate":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        result = score(rows, digest, args.inference, args.manifest, args.output_dir)
        print(json.dumps({key: result[key] for key in ("status", "challenge_rows", "scored_tag_groups", "eligible_tag_tests")}, indent=2))


if __name__ == "__main__":
    main()
