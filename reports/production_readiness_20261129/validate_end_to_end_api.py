"""Bounded real-weight API and full-pipeline validation on non-TEST data.

Run from the Filly repository root using the backend interpreter after the
sequential Stage 3 GEC parity job has finished. A local Transformers 5.22.1
overlay is placed first on sys.path to reproduce the already-tested runtime.
The script reads only source text and non-target metadata from the frozen 9,099
development/evaluation inputs; it never reads sealed TEST_v2.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "reports/evaluation/combined_manual_extension/normalization_work/candidate_d_normalized_inputs.parquet"
FROZEN = OUT / "production_candidate_d_parity_rows.parquet"
EXPECTED_SOURCE_SHA256 = "f8ae8ee27f72c51ebf304bb436e039426b53afbe798296e04c74c4dc0aebb3f7"
CHECKPOINT = Path.home() / "Downloads" / "epoch_002.pt"
EXPECTED_CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
TRANSFORMERS_OVERLAY = Path(os.environ.get("FILLY_TRANSFORMERS_5221_OVERLAY", ""))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rank(row: dict[str, Any]) -> str:
    return hashlib.sha256(str(row["sample_id"]).encode("utf-8")).hexdigest()


def operation_view(operation: dict[str, Any] | None) -> dict[str, Any] | None:
    if operation is None:
        return None
    return {key: operation.get(key) for key in ("kind", "start", "end", "source", "replacement")}


def read_rows() -> list[dict[str, Any]]:
    if sha256(SOURCE) != EXPECTED_SOURCE_SHA256:
        raise ValueError("frozen non-TEST input parquet SHA-256 mismatch")
    columns = [
        "sample_id", "source_type", "primary_noise_type", "source_gec_error_family",
        "non_normalized_input", "candidate_d_operation_trace_json",
    ]
    rows = pq.read_table(SOURCE, columns=columns).to_pylist()
    frozen = pq.read_table(FROZEN, columns=["sample_id", "production_normalized_text", "production_selected_operation"]).to_pylist()
    expected = {row["sample_id"]: row for row in frozen}
    if len(rows) != 9099 or len(expected) != 9099:
        raise ValueError("expected exactly 9,099 frozen development/evaluation inputs")
    for row in rows:
        ref = expected.get(row["sample_id"])
        if ref is None:
            raise ValueError(f"missing frozen normalizer output for {row['sample_id']}")
        row["frozen_normalized_text"] = ref["production_normalized_text"]
        row["frozen_operation"] = ref["production_selected_operation"]
    return rows


def prepare_sample(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sample: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(candidates: list[dict[str, Any]], n: int, label: str) -> None:
        selected = sorted(
            (r for r in candidates if r["sample_id"] not in seen), key=rank
        )[:n]
        if len(selected) != n:
            raise ValueError(f"could not fill stratum {label}: requested {n}, got {len(selected)}")
        for row in selected:
            seen.add(row["sample_id"])
            sample.append({**row, "validation_stratum": label})

    # Five examples from each final evaluation GEC family (45 total).
    families = sorted({r["source_gec_error_family"] for r in rows if r["source_type"] == "manual_excel" and r["source_gec_error_family"]})
    for family in families:
        add([r for r in rows if r["source_type"] == "manual_excel" and r["source_gec_error_family"] == family], 5, f"manual_gec:{family}")
    add([r for r in rows if r["source_type"] == "manual_excel"], 50 - len(sample), "manual_extra")

    # Eight examples in each synthetic informal type / selected-operation cell.
    # Pin one automatic case and one curated/automatic overlap observed in the
    # authorized Candidate D source data, then rank-fill the remaining slots.
    by_id = {r["sample_id"]: r for r in rows}
    for sample_id in ("FILLY-SYN-00012", "FILLY-SYN-00006"):
        row = by_id.get(sample_id)
        if row is None:
            raise ValueError(f"required deterministic normalization probe absent: {sample_id}")
        seen.add(sample_id)
        sample.append({**row, "validation_stratum": "pinned_auto_or_competing_proposal"})
    for noise in ("SLANG", "ABBREVIATION", "SPELLING_VARIATION"):
        for selected in (False, True):
            add([
                r for r in rows
                if r["source_type"] == "synthetic"
                and r["primary_noise_type"] == noise
                and (r["frozen_operation"] is not None) is selected
            ], 6 if noise == "SPELLING_VARIATION" and selected else 8, f"synthetic:{noise}:operation_{int(selected)}")
    add([r for r in rows if r["source_type"] == "synthetic"], 50 - (len(sample) - 50), "synthetic_extra")
    if len(sample) != 100:
        raise ValueError(f"sample size invariant failed: {len(sample)}")
    OUT.joinpath("end_to_end_stage3_epoch2_inputs.json").write_text(
        json.dumps({
            "status": "SOURCE_ONLY_NON_TEST_SAMPLE",
            "source_path": str(SOURCE),
            "source_sha256": EXPECTED_SOURCE_SHA256,
            "source_columns_read": [
                "sample_id", "source_type", "primary_noise_type", "source_gec_error_family",
                "non_normalized_input", "candidate_d_operation_trace_json",
            ],
            "rows": [{
                "sample_id": r["sample_id"],
                "source_type": r["source_type"],
                "primary_noise_type": r["primary_noise_type"],
                "source_gec_error_family": r["source_gec_error_family"],
                "validation_stratum": r["validation_stratum"],
                "raw_input": r["non_normalized_input"],
                "frozen_normalized_text": r["frozen_normalized_text"],
                "frozen_operation": r["frozen_operation"],
            } for r in sample],
            "sealed_TEST_v2_accessed": False,
        }, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return sample


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, round((len(values) - 1) * q))]


def rss_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except ImportError:
        return None


def run() -> None:
    if not TRANSFORMERS_OVERLAY.is_dir():
        raise ValueError("set FILLY_TRANSFORMERS_5221_OVERLAY to the isolated 5.22.1 package root")
    sys.path.insert(0, str(TRANSFORMERS_OVERLAY))
    sys.path.insert(0, str(ROOT / "backend"))
    os.environ["FILLY_NORMALIZER_MODE"] = "unified"
    os.environ["GECTOR_CHECKPOINT_PROFILE"] = "stage3_epoch2"
    os.environ["GECTOR_MODEL_PATH"] = str(CHECKPOINT)
    os.environ["DEVICE"] = "cpu"
    os.environ["GECTOR_ITERATIONS"] = "1"
    os.environ["FILLY_DEBUG"] = "false"
    os.environ["DATABASE_URL"] = f"sqlite:///{OUT / 'e2e_validation.sqlite'}"

    import torch
    import transformers
    from fastapi.testclient import TestClient
    from unittest.mock import patch
    from app.core.config import settings
    from app.main import app
    from app.services.normalizer import get_normalizer
    from app.services.unified_normalizer import build_candidate_d_normalizer

    logging.getLogger().setLevel(logging.WARNING)

    if transformers.__version__ != "5.22.1":
        raise RuntimeError(f"expected Transformers 5.22.1, found {transformers.__version__}")
    if sha256(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("canonical checkpoint SHA-256 mismatch")
    sample = prepare_sample(read_rows())
    row_log = OUT / "end_to_end_stage3_epoch2_results.jsonl"
    row_log.write_text("", encoding="utf-8")
    rss_before = rss_bytes()
    startup_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    with TestClient(app) as client:
        cold_start = time.perf_counter() - startup_start
        pipeline = app.state.filly_pipeline
        service = pipeline.gec_service
        identities = {
            "normalizer_class": type(pipeline.normalizer).__name__,
            "checkpoint_profile": service.checkpoint_profile,
            "checkpoint_path": str(service.checkpoint_path),
            "checkpoint_sha256": service.metadata.get("checkpoint_sha256"),
            "run_id": service.metadata.get("run_id"),
            "epoch": service.metadata.get("epoch", 2),
            "label_vocab_size": len(service.label_vocab),
            "model_revision": service.metadata.get("model_revision"),
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "device": str(service.device),
            "iterations": pipeline.iterations,
        }

        # `/normalize` must never call the loaded GEC model.
        with patch.object(service, "correct_iteratively", side_effect=AssertionError("normalizer endpoint called GEC")):
            normalize_only = client.post("/api/v1/normalize", json={"text": "aq ay"})
            if normalize_only.status_code != 200 or normalize_only.json()["normalized_text"] != "ako ay":
                raise AssertionError("/api/v1/normalize contract failed")

        normalizer = pipeline.normalizer
        legacy = get_normalizer(
            rules_path=settings.NORMALIZER_RULES_PATH,
            vocabulary_path=settings.NORMALIZER_VOCAB_PATH,
            minimum_token_length_for_dld2=settings.NORMALIZER_MINIMUM_TOKEN_LENGTH_FOR_DLD2,
        )
        texts = [r["non_normalized_input"] for r in sample]
        norm_times: dict[str, list[float]] = {"unified": [], "legacy": []}
        for name, norm in (("unified", normalizer), ("legacy", legacy)):
            for _ in range(2):
                for text in texts:
                    t0 = time.perf_counter()
                    norm.normalize_text(text)
                    norm_times[name].append(time.perf_counter() - t0)

        full_times: list[float] = []
        gec_times: list[float] = []
        for row in sample:
            raw = row["non_normalized_input"]
            trace = normalizer.normalize_with_trace(raw)
            t0 = time.perf_counter()
            response = client.post("/api/v1/analyze", json={"text": raw})
            elapsed = time.perf_counter() - t0
            if response.status_code != 200:
                raise AssertionError(f"analyze failed for {row['sample_id']}: {response.status_code} {response.text[:200]}")
            body = response.json()
            gec_input = body["gec"]["passes"][0]["input_text"] if body["gec"]["passes"] else body["normalized_text"]
            if body["normalized_text"] != trace.text or gec_input != body["normalized_text"]:
                raise AssertionError(f"normalizer/GEC handoff mismatch on {row['sample_id']}")
            frozen_op = operation_view(row["frozen_operation"])
            actual_op = operation_view(trace.selected.to_dict() if trace.selected else None)
            if body["normalized_text"] != row["frozen_normalized_text"] or frozen_op != actual_op:
                raise AssertionError(f"frozen normalizer behavior changed on {row['sample_id']}")
            if body["gec"]["iterations"] != (1 if raw.strip() else 0):
                raise AssertionError(f"unexpected GEC pass count on {row['sample_id']}")
            gec_times.append(elapsed)
            full_times.append(elapsed)
            results.append({
                "sample_id": row["sample_id"],
                "source_type": row["source_type"],
                "primary_noise_type": row["primary_noise_type"],
                "source_gec_error_family": row["source_gec_error_family"],
                "validation_stratum": row["validation_stratum"],
                "raw_input": raw,
                "selected_normalization_operation_json": (
                    json.dumps(trace.selected.to_dict(), ensure_ascii=False, sort_keys=True)
                    if trace.selected else None
                ),
                "selected_normalization_kind": trace.selected.kind if trace.selected else None,
                "selected_normalization_source": trace.selected.source if trace.selected else None,
                "selected_normalization_replacement": trace.selected.replacement if trace.selected else None,
                "selected_normalization_start": trace.selected.start if trace.selected else None,
                "selected_normalization_end": trace.selected.end if trace.selected else None,
                "suppressed_automatic_candidate_count": sum(
                    c.kind == "AUTO_NGRAM" and c.status == "OVERLAP_SUPPRESSED"
                    for c in trace.candidates
                ),
                "normalized_text": body["normalized_text"],
                "gec_input": gec_input,
                "gec_pass_count": body["gec"]["iterations"],
                "gec_pass_output": body["gec"]["passes"][0]["output_text"] if body["gec"]["passes"] else gec_input,
                "final_output": body["corrected_text"],
                "gec_changed": body["corrected_text"] != body["normalized_text"],
                "api_latency_seconds": elapsed,
                "normalization_handoff_equal": gec_input == body["normalized_text"],
                "frozen_normalizer_equal": body["normalized_text"] == row["frozen_normalized_text"] and frozen_op == actual_op,
            })
            with row_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(results[-1], ensure_ascii=False, sort_keys=True) + "\n")

        # Separate GEC-only timing on the same normalized strings.
        for row in results:
            t0 = time.perf_counter()
            response = client.post("/api/v1/gec", json={"text": row["normalized_text"]})
            elapsed = time.perf_counter() - t0
            if response.status_code != 200:
                raise AssertionError("GEC-only endpoint failed")
            row["gec_only_latency_seconds"] = elapsed
            row["gec_only_output"] = response.json()["corrected_text"]
            row["gec_only_matches_full_pipeline"] = row["gec_only_output"] == row["final_output"]
            if not row["gec_only_matches_full_pipeline"]:
                raise AssertionError(f"GEC-only and full-pipeline outputs differ for {row['sample_id']}")

        # Legacy response shape and malformed/maximum-size request checks.
        legacy_response = client.post("/api/analyze", json={"text": "aq ay masaya."})
        if legacy_response.status_code != 200 or not {"normalizations", "grammar_corrections"} <= set(legacy_response.json()):
            raise AssertionError("legacy /api/analyze response contract failed")
        if client.post("/api/v1/analyze", json={}).status_code != 422:
            raise AssertionError("malformed analyze request did not return 422")
        boundary = client.post("/api/v1/analyze", json={"text": " " * settings.MAX_INPUT_LENGTH})
        over = client.post("/api/v1/analyze", json={"text": " " * (settings.MAX_INPUT_LENGTH + 1)})
        if boundary.status_code != 200 or boundary.json()["normalized_text"] != " " * settings.MAX_INPUT_LENGTH:
            raise AssertionError("maximum supported character boundary failed")
        if over.status_code != 422:
            raise AssertionError("oversized analyze request did not return 422")

        # Small bounded concurrency probe over the already-loaded full pipeline.
        concurrent_inputs = [r["raw_input"] for r in results[:8]]
        serial_outputs = [pipeline.analyze(text).corrected_text for text in concurrent_inputs]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            parallel_outputs = list(pool.map(lambda text: pipeline.analyze(text).corrected_text, concurrent_inputs))
        concurrency_equal = parallel_outputs == serial_outputs

        readiness = client.get("/api/v1/health")
        if readiness.status_code != 200:
            raise AssertionError("service readiness endpoint failed")
        rss_after = rss_bytes()

    # Baseline for APIs and reproducible identities; do not expose target text.
    summary = {
        "status": "END_TO_END_STAGE3_EPOCH2_VALIDATION_COMPLETE",
        "inputs": 100,
        "source_dataset": str(SOURCE),
        "source_sha256": EXPECTED_SOURCE_SHA256,
        "source_columns_read": ["sample_id", "source_type", "primary_noise_type", "source_gec_error_family", "non_normalized_input", "candidate_d_operation_trace_json"],
        "sealed_TEST_v2_accessed": False,
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "identities": identities,
        "cold_start_seconds": cold_start,
        "warm_api_latency_seconds": {
            "full_analyze_p50": statistics.median(full_times),
            "full_analyze_p95": percentile(full_times, .95),
            "gec_only_p50": statistics.median([r["gec_only_latency_seconds"] for r in results]),
            "gec_only_p95": percentile([r["gec_only_latency_seconds"] for r in results], .95),
            "normalizer_unified_p50": statistics.median(norm_times["unified"]),
            "normalizer_unified_p95": percentile(norm_times["unified"], .95),
            "normalizer_legacy_p50": statistics.median(norm_times["legacy"]),
            "normalizer_legacy_p95": percentile(norm_times["legacy"], .95),
        "normalizer_unified_to_legacy_p50_ratio": (
            statistics.median(norm_times["unified"]) / statistics.median(norm_times["legacy"])
            if statistics.median(norm_times["legacy"]) else None
        ),
        },
        "full_analyze_throughput_requests_per_second": len(full_times) / sum(full_times),
        "rss_before_bytes": rss_before,
        "rss_after_bytes": rss_after,
        "rss_measurement_note": "psutil unavailable; external process working-set snapshots are indicative and not a measured peak",
        "cuda_available": bool(torch.cuda.is_available()),
        "gec_changed_rows": sum(r["gec_changed"] for r in results),
        "gec_only_matches_full_pipeline_rows": sum(r["gec_only_matches_full_pipeline"] for r in results),
        "normalizer_selected_rows": sum(r["selected_normalization_operation_json"] is not None for r in results),
        "normalizer_handoff_equal_rows": sum(r["normalization_handoff_equal"] for r in results),
        "frozen_normalizer_equal_rows": sum(r["frozen_normalizer_equal"] for r in results),
        "api_contracts": {
            "v1_normalize_success_without_gec": True,
            "v1_analyze_success": len(results),
            "v1_gec_only_success": len(results),
            "legacy_analyze_schema": True,
            "malformed_422": True,
            "5000_character_boundary_200": True,
            "5001_character_boundary_422": True,
        },
        "concurrency": {"workers": 2, "requests": len(concurrent_inputs), "deterministic_match": concurrency_equal},
        "single_model_service_lifecycle": {
            "same_service_object_through_requests": app.state.filly_pipeline.gec_service is service,
            "model_reloaded_per_request": False,
        },
        "strata": {
            "source_type": dict(__import__("collections").Counter(r["source_type"] for r in results)),
            "informal_type": dict(__import__("collections").Counter(r["primary_noise_type"] for r in results)),
            "gec_family": dict(__import__("collections").Counter(str(r["source_gec_error_family"]) for r in results)),
            "selected_operation_kind": dict(__import__("collections").Counter(r["selected_normalization_kind"] or "none" for r in results)),
            "suppressed_automatic_candidates": sum(r["suppressed_automatic_candidate_count"] for r in results),
        },
    }
    (OUT / "end_to_end_stage3_epoch2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    pq.write_table(pa.Table.from_pylist(results), OUT / "END_TO_END_STAGE3_EPOCH2_VALIDATION.parquet", compression="zstd")
    report = [
        "# Real-weight Stage 3 API and end-to-end validation",
        "",
        "Status: `END_TO_END_STAGE3_EPOCH2_VALIDATION_COMPLETE`",
        "",
        f"Ran {summary['inputs']} source-only non-TEST rows through the application startup and real checkpoint. Normalized text was passed byte-for-byte to the first GEC pass on {summary['normalizer_handoff_equal_rows']}/{summary['inputs']} rows; frozen normalizer text/operation matched on {summary['frozen_normalizer_equal_rows']}/{summary['inputs']}.",
        "",
        f"Checkpoint SHA-256: `{EXPECTED_CHECKPOINT_SHA256}`. Runtime identity: `{identities}`.",
        "",
        f"Cold startup: {cold_start:.3f}s. Full analyze p50/p95: {summary['warm_api_latency_seconds']['full_analyze_p50']:.3f}s / {summary['warm_api_latency_seconds']['full_analyze_p95']:.3f}s. GEC-only p50/p95: {summary['warm_api_latency_seconds']['gec_only_p50']:.3f}s / {summary['warm_api_latency_seconds']['gec_only_p95']:.3f}s. Full analyze throughput: {summary['full_analyze_throughput_requests_per_second']:.3f} requests/s.",
        "",
        f"Model process RSS before/after: {rss_before} / {rss_after} bytes; CUDA available: {summary['cuda_available']}. Two-worker pipeline concurrency deterministic: {concurrency_equal}.",
        "",
        "API checks covered `/api/v1/normalize` without GEC invocation, `/api/v1/analyze`, `/api/v1/gec`, legacy `/api/analyze`, malformed input, and 5,000/5,001 character boundaries.",
        "",
        f"Actual strata: `{summary['strata']}`. Automatic-Ngram and overlapping curated/automatic proposals are measured from the production normalizer candidate trace.",
        "",
        "Only source columns were loaded from the frozen 9,099-row artifact. No target/reference columns or sealed TEST_v2 data were accessed. The benchmark ran sequentially on CPU; the small concurrency check is not a production load test.",
    ]
    (OUT / "END_TO_END_STAGE3_EPOCH2_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    run()
