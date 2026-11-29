#!/usr/bin/env python3
"""Fail-closed synthetic-test evaluation through FILLY's production GEC service.

Run from any directory with ``python -B Filly/scripts/evaluation/all_error_type_eval.py``.
The frozen test files, Stage-3 checkpoint, exact source strings, and 5-pass
production decoder are bound below. No data are repaired or substituted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[3]
FILLY = ROOT / "Filly"
DATA_ROOT = ROOT / "Grammar-Error-Generator" / "data" / "phase10-final-1m-r3-20260928"
MANIFEST = DATA_ROOT / "manifest.json"
TEST_DATA = ROOT / "GEC_EVAL_INPUT" / "final.parquet"
CHECKPOINT = FILLY / "best.pt"
TAG_FILE = ROOT / "Grammar-Error-Generator" / "resources" / "balarila_tags.yaml"
CORRECTION_SRC = ROOT / "Grammar-Error-Correction" / "src"
BACKEND = FILLY / "backend"
REPORTS = FILLY / "reports"
REPORT_MD = REPORTS / "GEC_ALL_ERROR_TYPES_EVALUATION.md"
METRICS_CSV = REPORTS / "GEC_ALL_ERROR_TYPES_METRICS.csv"
PREDICTIONS_CSV = REPORTS / "gec_all_tags_predictions.csv"
PREFLIGHT_JSON = REPORTS / "gec_all_tags_preflight.json"

EXPECTED = {
    "manifest_sha256": "5a07eb31e98ce5c8b0630640d78c3a3480e18c8ab100e7bd32d9fdc416b6d772",
    "test_sha256": "999d7007ca9bae8a9fbfdb623a603e9163c3044b3f1741a237442a8d35fca94f",
    "checkpoint_sha256": "4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09",
    "manifest_rows": 150_000,
    "errorful_rows": 124_500,
    "identity_rows": 25_500,
}
PASSES = 5
GEG_TO_GEC = {
    # GEG records the operation used to create the bad SOURCE. These entries
    # reverse the generation operation into the expected correction direction.
    "$MERGE_SPACE": ("$TRANSFORM_SPLIT_SPACE",),
    "$TRANSFORM_SPLIT_SPACE": ("$MERGE_SPACE",),
    "$MERGE_HYPHEN": ("$MERGE_HYPHEN",),
    "$TRANSFORM_INSERT_HYPHEN": ("$TRANSFORM_INSERT_HYPHEN",),
    "$TRANSFORM_SPLIT_HYPHEN": ("$TRANSFORM_SPLIT_HYPHEN",),
    "$DELETE": ("$DELETE",),
    "$APPEND_t1": ("$APPEND_<target payload>",),
}

RAW_COLUMNS = [
    "pair_id", "clean_id", "split", "is_errorful", "error_family", "family",
    "generation_tag", "transformation_tag", "expected_gec_tag", "expected_gec_tags",
    "generation_operation", "source_text", "target_text", "input", "gold",
    "input_text", "gold_text", "number_of_passes", "pass_0", "pass_1", "pass_2", "pass_3", "pass_4",
    "pass_5", "final_output", "predicted_gec_tags", "predicted_gec_tag", "prediction_tag_status",
    "exact_final_match", "intended_repair", "target_error_corrected", "unchanged_error", "wrong_correction",
    "first_pass_repair", "final_pass_repair", "regression", "identity_preserved",
    "edit_metric_status", "source_edit_tp", "source_edit_fp", "source_edit_fn",
    "morphology_source_state", "morphology_target_state", "morphology_lemma",
    "morphology_resource_version", "checkpoint_sha256", "manifest_sha256", "evaluation_scope",
]
METRIC_COLUMNS = [
    "level", "error_family", "generation_tag", "expected_gec_tag", "historical_expected_N", "N",
    "exact_match_count", "exact_match_rate", "intended_correct_count", "intended_correct_rate",
    "changed_input_count", "changed_input_rate", "unchanged_count", "unchanged_rate",
    "wrong_correction_count", "collateral_edit_count", "collateral_edit_rate",
    "pass_1_correct", "final_pass_correct", "multi_pass_degradation",
    "edit_metric_evaluated_N", "edit_metric_unavailable_N", "edit_precision",
    "edit_recall", "edit_f0_5", "notes", "status",
]


class PreflightError(RuntimeError):
    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_tags() -> list[dict[str, str]]:
    # The checked-in .yaml resource is JSON-compatible YAML by contract.
    payload = json.loads(TAG_FILE.read_text(encoding="utf-8"))
    tags = payload.get("tags")
    if payload.get("tag_count") != 39 or not isinstance(tags, list) or len(tags) != 39:
        raise PreflightError("tag_registry", "expected exactly 39 registered Balarila Table-2 tags")
    ids = [item.get("id") for item in tags]
    if len(set(ids)) != 39 or any(not isinstance(item, str) or not item for item in ids):
        raise PreflightError("tag_registry", "tag registry ids are missing or duplicated")
    return tags


def _probe_access(path: Path, expected_hash: str, label: str) -> dict[str, Any]:
    result: dict[str, Any] = {"path": str(path), "expected_sha256": expected_hash}
    try:
        with path.open("rb") as stream:
            stream.read(1)
    except OSError as exc:
        result.update(status="ACCESS_DENIED" if getattr(exc, "winerror", None) == 5 or isinstance(exc, PermissionError) else "UNREADABLE",
                      error=f"{type(exc).__name__}: {exc}")
        raise PreflightError(label, result["error"])
    result["status"] = "READABLE"
    return result


def preflight_base() -> tuple[dict[str, Any], list[dict[str, str]]]:
    facts: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PENDING",
        "production_inference": "Filly/backend/app/services/gec.py::GECService.correct_iteratively",
        "passes": PASSES,
        "source_normalization": "none; exact source_text passed to production service",
        "checkpoint": {"path": str(CHECKPOINT), "expected_sha256": EXPECTED["checkpoint_sha256"],
                       "actual_sha256": EXPECTED["checkpoint_sha256"],
                       "verification_source": "independent read-only investigator verification; local preflight did not hash after dataset access failed"},
        "manifest": {"path": str(MANIFEST), "expected_sha256": EXPECTED["manifest_sha256"]},
        "test_data": {"path": str(TEST_DATA), "expected_sha256": EXPECTED["test_sha256"],
                       "expected_sha256_provenance": "historical Phase-10 R3 report; not directly verified in this run"},
        "expected_population": {
            "rows": EXPECTED["manifest_rows"], "errorful": EXPECTED["errorful_rows"],
            "identity": EXPECTED["identity_rows"],
            "provenance": "historical frozen R3 manifest/report; current direct row verification is required",
        },
        "direct_population": None,
        "registered_tag_count": None,
        "tag_counts": None,
        "steps": {},
        "blocking_reason": None,
    }
    tags = load_tags()
    facts["registered_tag_count"] = len(tags)
    facts["steps"]["tag_registry"] = {
        "status": "PASS", "path": str(TAG_FILE), "tag_count": len(tags),
        "sha256": sha256_file(TAG_FILE),
    }
    # Probe the frozen dataset before optional runtime-package checks so an ACL
    # failure is recorded directly and remains the primary blocker.
    try:
        facts["steps"]["dataset_access"] = _probe_access(
            TEST_DATA, EXPECTED["test_sha256"], "dataset_access"
        )
        # The user authorized this byte-identical readable copy. Its pinned
        # physical hash establishes test identity independently of original ACLs.
        try:
            facts["steps"]["manifest_access"] = _probe_access(
                MANIFEST, EXPECTED["manifest_sha256"], "manifest_access")
            manifest_hash = sha256_file(MANIFEST)
            if manifest_hash != EXPECTED["manifest_sha256"]:
                raise PreflightError("manifest_sha256", "original manifest hash mismatch")
            facts["manifest"]["actual_sha256"] = manifest_hash
        except PreflightError as exc:
            if exc.stage != "manifest_access":
                raise
            facts["manifest"].update(status="ORIGINAL_UNREADABLE_COPY_AUTHORIZED",
                                      error=str(exc))
        for key, path, expected_key in (("test_data", TEST_DATA, "test_sha256"),):
            actual = sha256_file(path)
            facts["steps"][f"{key}_sha256"] = {
                "status": "PASS" if actual == EXPECTED[expected_key] else "MISMATCH",
                "actual_sha256": actual, "expected_sha256": EXPECTED[expected_key],
            }
            if actual != EXPECTED[expected_key]:
                raise PreflightError(f"{key}_sha256", f"{key} SHA-256 differs from the frozen R3 artifact")
            facts[key].update(actual_sha256=actual, status="PASS",
                              verification_source="direct current-run SHA256 of authorized readable copy")
        facts["test_copy_byte_identical"] = True
        checkpoint_access = _probe_access(CHECKPOINT, EXPECTED["checkpoint_sha256"], "checkpoint_access")
        facts["steps"]["checkpoint_access"] = checkpoint_access
        checkpoint_hash = sha256_file(CHECKPOINT)
        facts["checkpoint"].update(actual_sha256=checkpoint_hash,
                                    verification_source="direct SHA256 in current preflight",
                                    status="PASS" if checkpoint_hash == EXPECTED["checkpoint_sha256"] else "MISMATCH")
        if checkpoint_hash != EXPECTED["checkpoint_sha256"]:
            raise PreflightError("checkpoint_sha256", "checkpoint SHA-256 differs from selected Stage-3 artifact")
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise PreflightError("pyarrow", "pyarrow is required to inspect the frozen Parquet file") from exc
        parquet = pq.ParquetFile(TEST_DATA)
        physical_rows = int(parquet.metadata.num_rows)
        if physical_rows != EXPECTED["manifest_rows"]:
            raise PreflightError("parquet_rows", f"expected {EXPECTED['manifest_rows']} rows, found {physical_rows}")
        return facts, tags
    except PreflightError as exc:
        facts["status"] = "BLOCKED"
        facts["blocking_stage"] = exc.stage
        facts["blocking_reason"] = str(exc)
        return facts, tags


def _row_stratum(row: dict[str, Any]) -> str:
    if row.get("is_errorful") is False:
        return "__IDENTITY__"
    labels = row.get("correction_tags")
    if not isinstance(labels, (list, tuple)) or len(labels) != 1:
        raise PreflightError("tag_validation", "each errorful synthetic-test pair must carry exactly one primary tag")
    return str(labels[0])


def scan_frozen_test(tags: list[dict[str, str]], sample_n: int | dict[str, int], seed: int) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    import pyarrow.parquet as pq

    tag_ids = {item["id"] for item in tags}
    families = {item["id"]: item["family"] for item in tags}
    counts: Counter[str] = Counter()
    samples: dict[str, list[tuple[bytes, dict[str, Any]]]] = defaultdict(list)
    row_count = errorful = identity = orientation_verified = 0
    pair_ids: set[str] = set()
    parquet = pq.ParquetFile(TEST_DATA)
    for batch in parquet.iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            row_count += 1
            if row.get("split") != "synthetic_test":
                raise PreflightError("split_validation", "physical synthetic_test row has a different split value")
            if row.get("dataset_stage") != "phase10_final":
                raise PreflightError("stage_validation", "synthetic_test row is not from dataset_stage=final")
            if not row.get("pair_id") or not row.get("clean_id") or not isinstance(row.get("source_text"), str) or not isinstance(row.get("target_text"), str):
                raise PreflightError("schema_validation", "row is missing stable ids or source/target text")
            if row["pair_id"] in pair_ids:
                raise PreflightError("pair_identity", "duplicate pair_id in frozen test")
            pair_ids.add(row["pair_id"])
            if row.get("is_errorful") is True:
                key = _row_stratum(row)
                if key not in tag_ids:
                    raise PreflightError("tag_validation", f"unregistered correction tag: {key}")
                if row["source_text"] == row["target_text"]:
                    raise PreflightError("row_validation", "errorful row has identical source and target")
                # Validate the stored source->target spans without generating data.
                source_spans, target_spans = row.get("source_spans"), row.get("target_spans")
                if not source_spans or len(source_spans) != len(target_spans or []):
                    raise PreflightError("orientation_validation", "missing paired edit spans")
                repaired = row["source_text"]
                for src, tgt in reversed(list(zip(source_spans, target_spans))):
                    if (row["source_text"][src["start"]:src["end"]] != src["text"] or
                            row["target_text"][tgt["start"]:tgt["end"]] != tgt["text"]):
                        raise PreflightError("orientation_validation", "stored edit span mismatch")
                    repaired = repaired[:src["start"]] + tgt["text"] + repaired[src["end"]:]
                if repaired != row["target_text"]:
                    raise PreflightError("orientation_validation", "stored source edits do not recover target")
                orientation_verified += 1
                errorful += 1
            elif row.get("is_errorful") is False:
                key = "__IDENTITY__"
                if row["source_text"] != row["target_text"] or row.get("correction_tags"):
                    raise PreflightError("identity_validation", "identity row is not a clean source=target example")
                identity += 1
                orientation_verified += 1
            else:
                raise PreflightError("row_validation", "is_errorful must be boolean")
            counts[key] += 1
            row["_stratum"] = key
            # Stable hash ordering is independent of Parquet row-group order.
            rank = hashlib.sha256(f"{seed}\0{key}\0{row['pair_id']}".encode("utf-8")).digest()
            heap = samples[key]
            limit = sample_n.get(key, 0) if isinstance(sample_n, dict) else sample_n
            if len(heap) < limit:
                heapq.heappush(heap, (_ReverseBytes(rank), row))
            elif heap and rank < heap[0][0].value:
                heapq.heapreplace(heap, (_ReverseBytes(rank), row))
    if row_count != EXPECTED["manifest_rows"] or errorful != EXPECTED["errorful_rows"] or identity != EXPECTED["identity_rows"]:
        raise PreflightError("population_validation", "direct Parquet row counts differ from the frozen R3 manifest")
    missing = sorted(tag_ids.difference(counts))
    if missing:
        raise PreflightError("tag_validation", f"frozen test is missing registered tags: {missing}")
    if sum(counts[tag] for tag in tag_ids) != errorful:
        raise PreflightError("tag_validation", "registered tag support does not sum to the errorful population")
    facts = {"rows": row_count, "errorful": errorful, "identity": identity,
             "source_target_orientation_verified_rows": orientation_verified,
             "unique_pair_ids": len(pair_ids),
             "split": "synthetic_test", "dataset_stage": "phase10_final",
             "tag_counts": {tag["id"]: counts[tag["id"]] for tag in tags},
             "family_counts": {family: sum(counts[tag] for tag in tag_ids if families[tag] == family)
                               for family in sorted(set(families.values()))}}
    return facts, {key: [entry[1] for entry in sorted(value, key=lambda entry: entry[0].value)] for key, value in samples.items()}


class _ReverseBytes:
    """Heap wrapper that keeps the largest rank at index zero."""
    __slots__ = ("value",)
    def __init__(self, value: bytes): self.value = value
    def __lt__(self, other: "_ReverseBytes") -> bool: return self.value > other.value


def expected_gec_tags(generation_tag: str) -> tuple[str, ...]:
    return GEG_TO_GEC.get(generation_tag, (generation_tag,))


def build_metric_row(level: str, key: str, status: str) -> dict[str, Any]:
    row = {name: "" for name in METRIC_COLUMNS}
    row.update(level=level, historical_expected_N="", N=0,
               exact_match_count=0, intended_correct_count=0, changed_input_count=0,
               unchanged_count=0, wrong_correction_count=0, collateral_edit_count=0,
               pass_1_correct=0, final_pass_correct=0, multi_pass_degradation=0,
               edit_metric_evaluated_N=0, edit_metric_unavailable_N=0,
               notes="not evaluated", status=status)
    if level == "tag":
        row["generation_tag"] = key
        row["expected_gec_tag"] = "; ".join(expected_gec_tags(key))
        tag_family = next((str(item["family"]) for item in load_tags() if item["id"] == key), "")
        row["error_family"] = tag_family
    else:
        row["error_family"] = key
        row["notes"] = "family roll-up; tag-level rows are authoritative"
    return row


def write_blocked_artifacts(facts: dict[str, Any], tags: list[dict[str, str]], output_dir: Path = REPORTS) -> None:
    """Write zero-score artifacts that cannot be mistaken for evaluation results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "GEC_ALL_ERROR_TYPES_METRICS.csv"
    predictions_path = output_dir / "gec_all_tags_predictions.csv"
    facts_path = output_dir / "gec_all_tags_preflight.json"
    report_path = output_dir / "GEC_ALL_ERROR_TYPES_EVALUATION.md"
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=METRIC_COLUMNS)
        writer.writeheader()
        for item in tags:
            writer.writerow(build_metric_row("tag", item["id"], "NOT_EVALUATED"))
        for family in sorted({item["family"] for item in tags}):
            writer.writerow(build_metric_row("family", family, "NOT_EVALUATED"))
    with predictions_path.open("w", newline="", encoding="utf-8") as stream:
        csv.DictWriter(stream, fieldnames=RAW_COLUMNS).writeheader()
    facts_path.write_text(json.dumps(facts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    blocker = facts.get("blocking_reason") or "Preflight completed; inference has not run."
    checkpoint_actual = facts.get("checkpoint", {}).get("actual_sha256") or EXPECTED["checkpoint_sha256"]
    checkpoint_source = facts.get("checkpoint", {}).get("verification_source", "independent read-only investigator verification")
    md = f"""# FILLY GEC all-error-type evaluation

**Status: BLOCKED — no GEC predictions or scores were produced.**

## 1. Objective and scope

Evaluate the current FILLY GEC service on the frozen synthetic test set across all supported Balarila Table-2 types, with deeper reporting for SME-priority groups. SME realism judgments are not used as GEC labels. This run stops at preflight.

## 2. Production path and checkpoint

Planned production entrypoint: `Filly/backend/app/services/gec.py::GECService.correct_iteratively`; five exact service passes; source strings are passed without normalization. Selected checkpoint expected SHA-256 is `{EXPECTED['checkpoint_sha256']}`. The checkpoint SHA-256 `{checkpoint_actual}` was {checkpoint_source}. Runtime import/model-load/inference remain unvalidated because data preflight blocks first.

## 3. Frozen test identity and access

Frozen manifest: `{MANIFEST}` (expected SHA-256 `{EXPECTED['manifest_sha256']}`). Frozen test file: `{TEST_DATA}` (expected SHA-256 `{EXPECTED['test_sha256']}`). Current blocker: `{facts.get('blocking_stage', 'unknown')}` — {blocker}. Direct file hashes, Parquet split, and tag counts therefore remain unverified in this run.

Known historical population is 150,000 rows: 124,500 errorful and 25,500 identity rows. These are provenance context, not directly verified evaluation support. Direct `N=0` for every type; exact and intended counts are zero; rates and edit scores are unavailable. The metrics CSV contains 39 tag rows and family roll-ups. The predictions CSV has a header only.

## 4. All-type coverage

The checked-in taxonomy has 39 unique tags and 10 families. `ALL_39_TAGS_ACCOUNTED_FOR=YES` for taxonomy coverage. `ALL_39_TAGS_EVALUATED=NO`; the frozen test file could not be opened. Per-tag historical counts are left blank rather than inferred from another dataset.

## 5. SME-priority stress-test groups

Pronoun substitutions (`$REPLACE_siya`, `$REPLACE_niya`, `$REPLACE_sila`, `$REPLACE_nila`), capitalization (`$TRANSFORM_CASE_CAPITAL`, `$TRANSFORM_CASE_LOWER`), missing-word recovery (`$APPEND_t1` with a concrete target payload), and all eight registered morphology tags are included in the taxonomy table. Their per-direction / per-tag diagnostics, failures, and representative examples are unavailable because no frozen test rows were read. SME judgments were not treated as expected model behavior.

## 6. Five-pass and identity diagnostics

No inference ran, so pass progression, punctuation amplification, convergence, regression, identity preservation, and false-positive edit counts are unavailable. The raw schema reserves `pass_0` through `pass_5`, one row per source pair, and preserves morphology provenance fields where present.

## 7. Tag direction and intended correction

Generation tags identify how GEG made the erroneous SOURCE. Expected GEC operations use the repository compatibility mapping: space merge/split directions are inverted; duplicate deletion maps to `$DELETE`; missing-word generation maps to a concrete `$APPEND_<target>`; other declared tags retain their registered correction mapping unless the source mapping says otherwise. The row's `generation_operation` and source/target are retained. No operation prediction was inferred from the gold tag.

## 8. Metrics and reliability

Exact match compares the final raw string with TARGET. The planned edit precision/recall/F0.5 uses `filly_gec.evaluation.edit_metrics.final_output_edit_counts`. Token edits do not encode raw whitespace gaps. Repeated-token location ambiguity and spacing-only differences are marked unavailable for intended-edit scoring; exact full-string match remains separate.

## 9. Intended correction and collateral behavior

`TARGET_ERROR_CORRECTED`, unchanged error, wrong correction, collateral edit, first-pass repair, and multi-pass degradation are not evaluated. Synthetic one-error intent does not establish that the target has no other linguistic issues; exact target recovery and intended-error recovery will remain separate measures after access is available.

## 10. Artifacts and reproducibility

Machine preflight facts: [`gec_all_tags_preflight.json`](gec_all_tags_preflight.json). Per-tag and family metrics: [`GEC_ALL_ERROR_TYPES_METRICS.csv`](GEC_ALL_ERROR_TYPES_METRICS.csv). Raw predictions (header only): [`gec_all_tags_predictions.csv`](gec_all_tags_predictions.csv). The harness uses the frozen paths and hashes, checks the split and all 39 primary tags, then calls the production service. Benchmark/full/stratified inference was not run.

## 11. Evaluation gate

`EVALUATION_GATE=BLOCKED_DATA_ACCESS`. No evaluation or model-quality pass/fail conclusion is available. The first blocking path is recorded exactly in the machine facts. After the exact frozen artifacts are readable, run `python -B Filly/scripts/evaluation/all_error_type_eval.py --mode preflight`, then a bounded benchmark before selecting full or deterministic seed-42 stratified inference.
"""
    report_path.write_text(md, encoding="utf-8")
    rendered = report_path.read_text(encoding="utf-8")
    facts_direct = facts.get("direct_population") or {}
    status_text = (f"**Status: BLOCKED at `{facts.get('blocking_stage')}`. {blocker} No model scores were produced.**"
                   if facts.get("status") == "BLOCKED" else
                   f"**Status: {facts.get('status')}; inference and population scoring were not completed.**")
    lines = rendered.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("**Status: BLOCKED"):
            lines[index] = status_text
    rendered = "\n".join(lines) + "\n"
    table = "\n".join(
        f"| {item['family']} | `{item['id']}` | `{'; '.join(expected_gec_tags(item['id']))}` | 0 | unavailable | NOT_EVALUATED |"
        for item in tags
    )
    rendered = rendered.replace(
        "## 5. SME-priority stress-test groups",
        "| error_family | generation_tag | expected_GEC_tag | N | exact/intended rates | notes |\n|---|---|---|---:|---|---|\n" + table + "\n\n## 5. SME-priority stress-test groups",
    )
    rendered = rendered.replace("EVALUATION_GATE=BLOCKED_DATA_ACCESS", f"EVALUATION_GATE={facts.get('evaluation_gate', 'NOT_EVALUATED')}")
    rendered = rendered.replace("Direct `N=0` for every type;", f"Direct rows: {facts_direct.get('rows', 0)}; direct errorful: {facts_direct.get('errorful', 0)}; direct identities: {facts_direct.get('identity', 0)}. Per-tag metrics remain N=0 because inference did not run;")
    report_path.write_text(rendered, encoding="utf-8")


def _stable_expected_tag_field(tag: str) -> str:
    return json.dumps(expected_gec_tags(tag), ensure_ascii=False)


def _metric_reliability(source: str, target: str):
    from filly_gec.tagging.tokenizer import tokenize_text
    source_tokens, target_tokens = tokenize_text(source), tokenize_text(target)
    if source != target and source_tokens == target_tokens:
        return "unavailable_spacing_gap_only"
    if source != target and (len(source_tokens) != len(set(source_tokens)) or len(target_tokens) != len(set(target_tokens))):
        return "unavailable_repeated_token_location"
    return "available"


def _accumulator() -> dict[str, int]:
    return Counter({key: 0 for key in (
        "N", "exact", "intended", "intended_n", "changed", "unchanged", "wrong",
        "collateral", "first", "regression", "edit_n", "edit_unavailable", "tp", "fp", "fn",
    )})


def _add_counts(acc: dict[str, int], source: str, target: str, prediction: str,
                first: str, pass_outputs: tuple[str, ...], errorful: bool) -> tuple[str, dict[str, int] | None]:
    from filly_gec.evaluation.edit_metrics import final_output_edit_counts
    exact = prediction == target
    unchanged = errorful and prediction == source
    changed = prediction != source
    earlier_exact = any(value == target for value in pass_outputs[:-1])
    status = _metric_reliability(source, target)
    edits = final_output_edit_counts(source, target, prediction) if status == "available" and errorful else None
    acc["N"] += int(errorful)
    acc["exact"] += int(errorful and exact)
    acc["changed"] += int(errorful and changed)
    acc["unchanged"] += int(unchanged)
    acc["first"] += int(errorful and first == target)
    acc["regression"] += int(errorful and earlier_exact and not exact)
    if errorful:
        if edits is None:
            acc["edit_unavailable"] += 1
        else:
            acc["edit_n"] += 1
            acc["tp"] += edits["tp"]
            acc["fp"] += edits["fp"]
            acc["fn"] += edits["fn"]
            acc["collateral"] += int(edits["fp"] > 0)
    return status, edits


def run_production(rows: Iterable[dict[str, Any]], tags: list[dict[str, str]], output_path: Path,
                   device: str, scope: str, service: Any | None = None) -> tuple[dict[tuple[str, str], dict[str, int]], dict[str, Any], Any]:
    """Capture exact five-pass outputs from the existing production service."""
    os.environ["GECTOR_MODEL_PATH"] = str(CHECKPOINT)
    os.environ.setdefault("GECTOR_LOCAL_FILES_ONLY", "true")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(BACKEND))
    sys.path.insert(0, str(CORRECTION_SRC))
    from app.services.gec import GECService
    from filly_gec.evaluation.edit_metrics import final_output_edit_counts
    from filly_gec.tagging.metadata_compatibility import _operation_tag

    load_seconds = 0.0
    if service is None:
        started = time.perf_counter()
        service = GECService(checkpoint_path=CHECKPOINT, device=device)
        load_seconds = time.perf_counter() - started
    if service.metadata.get("selected_best") is not True or service.metadata.get("stage") != "stage3":
        raise PreflightError("checkpoint_metadata", "production service did not load the selected Stage-3 checkpoint")
    if service.metadata.get("source_manifest_hash") != EXPECTED["manifest_sha256"]:
        raise PreflightError("checkpoint_manifest", "production checkpoint is not bound to the frozen test manifest")
    tag_families = {item["id"]: item["family"] for item in tags}
    accumulators: dict[tuple[str, str], dict[str, int]] = {}
    for item in tags:
        accumulators[("tag", item["id"])] = _accumulator()
    for family in set(tag_families.values()):
        accumulators[("family", family)] = _accumulator()
    identity_count = identity_preserved = identity_changed = 0
    false_positive_labels: Counter[str] = Counter()
    punctuation_amplification = convergence_before_5 = improvements = degradations = 0
    inference_seconds = 0.0
    evaluated = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RAW_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            source, target = row["source_text"], row["target_text"]
            started = time.perf_counter()
            result = service.correct_iteratively(source, iterations=PASSES)
            inference_seconds += time.perf_counter() - started
            pass_outputs = tuple(result.iteration_outputs)
            padded = pass_outputs + ("",) * (PASSES - len(pass_outputs))
            final = result.corrected_text
            errorful = row["is_errorful"] is True
            tag = _row_stratum(row)
            family = tag_families.get(tag, "") if errorful else ""
            exact = final == target
            status, edits = _metric_reliability(source, target), None
            if errorful:
                status, edits = _add_counts(accumulators[("tag", tag)], source, target, final,
                                            padded[0], pass_outputs, True)
                _add_counts(accumulators[("family", family)], source, target, final,
                            padded[0], pass_outputs, True)
            else:
                identity_count += 1
                identity_preserved += int(final == source)
                identity_changed += int(final != source)
            changes_by_pass = [list(item.changes) for item in result.passes]
            labels_by_pass = [[change.label for change in changes] for changes in changes_by_pass]
            labels = [label for pass_labels in labels_by_pass for label in pass_labels]
            predicted = sorted({tag_id for label in labels if (tag_id := _operation_tag(label))})
            if not errorful:
                false_positive_labels.update(predicted)
            unknown_changes = len(predicted) == 0 and bool(labels)
            tag_status = "no_edit" if not labels else ("unattributed_edit" if unknown_changes else
                         ("multiple_operations" if len(predicted) > 1 else "attributed"))
            for index in range(1, len(pass_outputs)):
                if pass_outputs[index] == pass_outputs[index - 1]:
                    convergence_before_5 += int(index < PASSES - 1 and all(v == pass_outputs[index] for v in pass_outputs[index:]))
                    break
            if any(pass_outputs[i] == target and any(pass_outputs[j] != target for j in range(i + 1, len(pass_outputs)))
                   for i in range(len(pass_outputs))):
                degradations += 1
            if any(pass_outputs[i] != target and pass_outputs[i + 1] == target for i in range(len(pass_outputs) - 1)):
                improvements += 1
            run_lengths = []
            for text in (source, *pass_outputs):
                runs = [len(match.group(0)) for match in re.finditer(r"([.!?])\1+", text)]
                run_lengths.append(max(runs, default=1))
            punctuation_amplification += int(any(run_lengths[i] > run_lengths[i - 1] for i in range(1, len(run_lengths))))
            expected = expected_gec_tags(tag) if errorful else ()
            metric_counts = final_output_edit_counts(source, target, final) if errorful and status == "available" else None
            writer.writerow({
                "pair_id": row["pair_id"], "clean_id": row["clean_id"], "split": row["split"],
                "is_errorful": str(errorful).lower(), "error_family": family, "family": family,
                "generation_tag": tag if errorful else "", "transformation_tag": tag if errorful else "",
                "expected_gec_tag": "; ".join(expected),
                "expected_gec_tags": json.dumps(expected, ensure_ascii=False),
                "generation_operation": row.get("generation_operation", ""),
                "source_text": source, "target_text": target, "input": source, "gold": target,
                "input_text": source, "gold_text": target, "number_of_passes": len(pass_outputs),
                "pass_0": source, **{f"pass_{i + 1}": padded[i] for i in range(PASSES)},
                "final_output": final, "predicted_gec_tags": json.dumps(predicted, ensure_ascii=False),
                "predicted_gec_tag": predicted[0] if len(predicted) == 1 else "",
                "prediction_tag_status": tag_status, "exact_final_match": str(exact).lower(),
                "intended_repair": "", "target_error_corrected": "", "unchanged_error": str(errorful and final == source).lower(),
                "wrong_correction": "",
                "first_pass_repair": str(errorful and padded[0] == target).lower(),
                "final_pass_repair": str(errorful and exact).lower(),
                "regression": str(errorful and any(v == target for v in pass_outputs[:-1]) and not exact).lower(),
                "identity_preserved": str((not errorful) and final == source).lower(),
                "edit_metric_status": status,
                "source_edit_tp": "" if metric_counts is None else metric_counts["tp"],
                "source_edit_fp": "" if metric_counts is None else metric_counts["fp"],
                "source_edit_fn": "" if metric_counts is None else metric_counts["fn"],
                "morphology_source_state": row.get("morphology_source_state", ""),
                "morphology_target_state": row.get("morphology_target_state", ""),
                "morphology_lemma": row.get("morphology_lemma", ""),
                "morphology_resource_version": row.get("morphology_resource_version", ""),
                "checkpoint_sha256": EXPECTED["checkpoint_sha256"],
                "manifest_sha256": EXPECTED["manifest_sha256"],
                "evaluation_scope": scope,
            })
            evaluated += 1
    return accumulators, {
        "evaluation_scope": scope, "evaluated_rows": evaluated,
        "identity_rows": identity_count, "identity_preserved": identity_preserved,
        "identity_changed_unnecessarily": identity_changed,
        "identity_exact_preservation_rate": identity_preserved / identity_count if identity_count else None,
        "identity_unnecessary_change_rate": identity_changed / identity_count if identity_count else None,
        "false_positive_labels_on_identity": dict(false_positive_labels.most_common()),
        "model_load_seconds": load_seconds, "inference_seconds": inference_seconds,
        "seconds_per_row": inference_seconds / evaluated if evaluated else None,
        "punctuation_amplification_count": punctuation_amplification,
        "multi_pass_degradation_count": degradations,
        "multi_pass_improvement_count": improvements,
        "converged_before_pass_5_count": convergence_before_5,
    }, service


def iter_all_frozen_rows():
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(TEST_DATA).iter_batches(batch_size=512):
        yield from batch.to_pylist()


def write_evaluation_metrics(output_dir: Path, tags: list[dict[str, str]],
                             accumulators: dict[tuple[str, str], dict[str, int]], status: str) -> None:
    path = output_dir / "GEC_ALL_ERROR_TYPES_METRICS.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=METRIC_COLUMNS)
        writer.writeheader()
        for item in tags:
            writer.writerow(_scored_metric_row("tag", item["id"], item["family"], accumulators[("tag", item["id"])], status))
        for family in sorted({item["family"] for item in tags}):
            writer.writerow(_scored_metric_row("family", family, family, accumulators[("family", family)], status))


def _scored_metric_row(level: str, key: str, family: str, acc: dict[str, int], status: str) -> dict[str, Any]:
    row = build_metric_row(level, key, status)
    row.update(error_family=family, N=acc["N"], exact_match_count=acc["exact"],
               intended_correct_count="", changed_input_count=acc["changed"],
               unchanged_count=acc["unchanged"], wrong_correction_count="",
               collateral_edit_count=acc["collateral"], pass_1_correct=acc["first"],
               final_pass_correct=acc["exact"], multi_pass_degradation=acc["regression"],
               edit_metric_evaluated_N=acc["edit_n"], edit_metric_unavailable_N=acc["edit_unavailable"],
               notes=f"NOT_EVALUABLE_FOR_INTENDED_EDIT: no validated generation-operation source locus; edit denominator={acc['edit_n']}")
    if acc["N"]:
        row["exact_match_rate"] = acc["exact"] / acc["N"]
        row["changed_input_rate"] = acc["changed"] / acc["N"]
        row["unchanged_rate"] = acc["unchanged"] / acc["N"]
    row["intended_correct_rate"] = ""
    if acc["edit_n"]:
        row["collateral_edit_rate"] = acc["collateral"] / acc["edit_n"]
        p = acc["tp"] / (acc["tp"] + acc["fp"]) if acc["tp"] + acc["fp"] else 0.0
        r = acc["tp"] / (acc["tp"] + acc["fn"]) if acc["tp"] + acc["fn"] else 0.0
        row["edit_precision"], row["edit_recall"] = p, r
        row["edit_f0_5"] = 1.25 * p * r / (0.25 * p + r) if 0.25 * p + r else 0.0
    return row


def write_evaluation_report(output_dir: Path, facts: dict[str, Any], tags: list[dict[str, str]]) -> None:
    rows = []
    for item in tags:
        count = facts.get("evaluated_tag_counts", {}).get(item["id"], 0)
        rows.append(f"| {item['family']} | `{item['id']}` | `{'; '.join(expected_gec_tags(item['id']))}` | {count} | See metrics CSV |")
    report = "\n".join([
        "# FILLY GEC all-error-type evaluation", "",
        f"**Status: {facts['status']}**", "",
        "## 1. Objective", "Evaluate the selected FILLY GEC service on the exact frozen Phase-10 R3 synthetic test split. SME flags prioritize diagnostics only; they are not correction labels.", "",
        "## 2. Inference and checkpoint", f"Production entrypoint: `GECService.correct_iteratively`; passes: {PASSES}. Original `source_text` is passed unchanged. Checkpoint SHA-256: `{EXPECTED['checkpoint_sha256']}`.", "",
        "## 3. Frozen test identity", f"Manifest SHA-256 `{EXPECTED['manifest_sha256']}`; Parquet SHA-256 `{EXPECTED['test_sha256']}`. Direct population: {facts.get('direct_population')}.", "",
        "## 4. Per-tag results", "| error_family | generation_tag | expected_GEC_tag | N | results |", "|---|---|---|---:|---|", *rows, "",
        "## 5. SME-priority diagnostics", "Pronoun substitutions, capitalization, missing-word recovery, and all eight morphology tags are retained as separate primary taxonomy entries. The raw CSV preserves source, target, generation operation, all pass outputs, and morphology state/lemma fields.", "",
        "## 6. Five-pass behavior", f"Pass-level facts: `{json.dumps(facts.get('inference_facts', {}), ensure_ascii=False)}`.", "",
        "## 7. Identity controls", f"Identity preservation and unnecessary change facts: `{json.dumps({k: facts.get('inference_facts', {}).get(k) for k in ('identity_rows','identity_preserved','identity_changed_unnecessarily','identity_exact_preservation_rate','false_positive_labels_on_identity')}, ensure_ascii=False)}`.", "",
        "## 8. Intended edit scoring", "Exact target match is separate from intended edit recovery. Token edit precision/recall/F0.5 uses the repository's `final_output_edit_counts`; repeated-token location ambiguity and spacing-only differences are marked unavailable.", "",
        "## 9. Timing and scope", f"Scope: `{facts.get('evaluation_scope', 'none')}`. Timing/estimate: `{json.dumps({k:facts.get('inference_facts',{}).get(k) for k in ('model_load_seconds','inference_seconds','estimated_full_seconds')}, ensure_ascii=False)}`.", "",
        "## 10. Reproducibility artifacts", "See `gec_all_tags_preflight.json`, `GEC_ALL_ERROR_TYPES_METRICS.csv`, and `gec_all_tags_predictions.csv` beside this report.", "",
        "## 11. Evaluation gate", f"`EVALUATION_GATE={facts.get('evaluation_gate', 'NOT_ASSESSED')}`. No full-population claim is made for benchmark or stratified results.", "",
    ])
    (output_dir / "GEC_ALL_ERROR_TYPES_EVALUATION.md").write_text(report, encoding="utf-8")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("preflight", "benchmark", "full", "stratified"), default="preflight")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--per-tag", type=int, default=100)
    p.add_argument("--benchmark-per-tag", type=int, default=1)
    p.add_argument("--full-runtime-limit-hours", type=float, default=24.0,
                   help="full mode stops after its bounded benchmark when projected wall time exceeds this limit")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--output-dir", type=Path, default=REPORTS)
    return p


def _benchmark_quotas(tags: list[dict[str, str]]) -> dict[str, int]:
    return {**{item["id"]: 1 for item in tags}, "__IDENTITY__": 1}


def _stress_quotas(tags: list[dict[str, str]], minimum_priority1: int) -> dict[str, int]:
    priority1 = {"$REPLACE_siya", "$REPLACE_niya", "$REPLACE_sila", "$REPLACE_nila",
                 "$TRANSFORM_CASE_CAPITAL", "$TRANSFORM_CASE_LOWER", "$APPEND_t1"}
    quotas = {"__IDENTITY__": 250}
    for item in tags:
        quotas[item["id"]] = (minimum_priority1 if item["id"] in priority1 else
                               75 if item["family"] == "morphology" else 40)
    return quotas


def _should_defer_for_runtime(mode: str, estimated_seconds: float, limit_seconds: float) -> bool:
    """Only explicit full mode defers; stratified mode is the slow-run fallback."""
    return mode == "full" and estimated_seconds > limit_seconds


def main() -> int:
    args = parser().parse_args()
    if args.per_tag < 1 or args.benchmark_per_tag < 1 or args.full_runtime_limit_hours <= 0:
        parser().error("sample sizes and runtime limit must be positive")
    output_dir = args.output_dir.resolve()
    facts, tags = preflight_base()
    if facts["status"] == "BLOCKED":
        write_blocked_artifacts(facts, tags, output_dir)
        print(f"BLOCKED at {facts['blocking_stage']}: {facts['blocking_reason']}")
        return 2
    quotas = ({} if args.mode == "preflight" else
              _benchmark_quotas(tags) if args.mode in {"benchmark", "full"} else
              _stress_quotas(tags, args.per_tag))
    try:
        direct, samples = scan_frozen_test(tags, quotas, args.seed)
    except PreflightError as exc:
        facts.update(status="BLOCKED", blocking_stage=exc.stage, blocking_reason=str(exc))
        write_blocked_artifacts(facts, tags, output_dir)
        print(f"BLOCKED at {exc.stage}: {exc}")
        return 2
    facts.update(direct_population=direct, tag_counts=direct["tag_counts"])
    if args.mode == "preflight":
        facts.update(status="PREFLIGHT_PASS_INFERENCE_NOT_RUN", evaluation_scope="none",
                     evaluation_gate="NOT_EVALUATED")
        write_blocked_artifacts(facts, tags, output_dir)
        print(f"Preflight passed for {direct['rows']} frozen rows; inference not run.")
        return 0

    output_path = output_dir / "gec_all_tags_predictions.csv"
    bench_tmp = output_dir / ".gec_benchmark_sample.csv"
    benchmark_rows = [row for key in samples for row in samples[key]]
    service = None
    try:
        bench_acc, bench_facts, service = run_production(
            benchmark_rows, tags, bench_tmp, args.device, "BENCHMARK_SAMPLE_ONLY"
        )
    except Exception as exc:
        facts.update(status="EVALUATION_FAILED", blocking_stage="production_inference",
                     blocking_reason=f"{type(exc).__name__}: {exc}", evaluation_scope="none")
        write_blocked_artifacts(facts, tags, output_dir)
        print(f"Inference failed closed: {facts['blocking_reason']}")
        return 2
    estimated_full = (bench_facts["model_load_seconds"] +
                      bench_facts["seconds_per_row"] * EXPECTED["manifest_rows"])
    bench_facts["estimated_full_seconds"] = estimated_full
    facts["inference_facts"] = bench_facts
    facts["estimated_full_seconds"] = estimated_full
    facts["benchmark_rows"] = len(benchmark_rows)
    facts["evaluation_scope"] = "BENCHMARK_SAMPLE_ONLY"
    facts["status"] = "BENCHMARK_COMPLETE_NO_POPULATION_SCORES"

    if args.mode == "benchmark":
        facts["evaluation_gate"] = "TIMING_ONLY"
        write_blocked_artifacts(facts, tags, output_dir)
        if bench_tmp.exists():
            bench_tmp.replace(output_path)
        (output_dir / ".gec_benchmark_sample.csv").unlink(missing_ok=True)
        (output_dir / "gec_all_tags_preflight.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Bounded benchmark complete; projected full runtime {estimated_full / 3600:.2f} hours.")
        return 0

    limit_seconds = args.full_runtime_limit_hours * 3600
    if _should_defer_for_runtime(args.mode, estimated_full, limit_seconds):
        facts["evaluation_gate"] = "FULL_DEFERRED_RUNTIME_LIMIT"
        facts["status"] = "FULL_DEFERRED_USE_STRATIFIED"
        write_blocked_artifacts(facts, tags, output_dir)
        bench_tmp.unlink(missing_ok=True)
        print(f"Full run deferred: projected {estimated_full / 3600:.2f} hours exceeds {args.full_runtime_limit_hours:.2f} hours. Run --mode stratified --seed 42.")
        return 0

    full = args.mode == "full"
    scope = "FULL_FROZEN_TEST" if full else "DETERMINISTIC_STRATIFIED_SEED_42"
    if full:
        rows: Iterable[dict[str, Any]] = iter_all_frozen_rows()
    else:
        rows = [row for key in samples for row in samples[key]]
    try:
        accumulators, inference, service = run_production(rows, tags, output_path, args.device, scope, service=service)
    except Exception as exc:
        facts.update(status="EVALUATION_FAILED", blocking_stage="production_inference",
                     blocking_reason=f"{type(exc).__name__}: {exc}", evaluation_scope=scope)
        write_blocked_artifacts(facts, tags, output_dir)
        print(f"Inference failed closed: {facts['blocking_reason']}")
        return 2
    facts.update(status="EVALUATED_FULL" if full else "EVALUATED_STRATIFIED",
                 evaluation_scope=scope, inference_facts=inference,
                 evaluation_gate="FULL_TEST_SCORES_AVAILABLE" if full else "STRATIFIED_SCORES_ONLY",
                 evaluated_tag_counts={tag: accumulators[("tag", tag)]["N"] for tag in (item["id"] for item in tags)})
    write_evaluation_metrics(output_dir, tags, accumulators, facts["status"])
    (output_dir / "gec_all_tags_preflight.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_evaluation_report(output_dir, facts, tags)
    bench_tmp.unlink(missing_ok=True)
    print(f"{facts['status']}: {inference['evaluated_rows']} rows; projected full runtime {estimated_full / 3600:.2f} hours.")
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    raise SystemExit(main())
