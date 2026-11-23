"""Frozen candidate-input Stage 3 inference for the 8,199-row tuning challenge.

This module deliberately has no normalizer import or rule execution path. Its
only model inputs are candidate_normalizer_output values already frozen in the
candidate Parquet.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "native"))

CHALLENGE_INPUT_SHA256 = "29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f"
OLD_INFERENCE_SHA256 = "1db04d7a21a4b745dcb19a94944d2a4efd91b64562347088cf08326f98be0c54"
OLD_INFERENCE_MANIFEST_SHA256 = "f37812a04c513d08d28b91d828018ad400a304a7051c03e8e5d41a708dc6cfe4"
PRIOR_CANDIDATE_SHA256 = "99a92c4a1199ed496cda7559c0e5f9adaaf2ac460cd576a9cf17d1bc26b147db"
PRIOR_CANDIDATE_MANIFEST_SHA256 = "e7772ba61032f5f29f4796b33672284afef00ac2e184f615c7e2861e9d090ca5"
PRIOR_CANDIDATE_OUTPUT_SHA256 = "1ffbf51096560a36c79609bea65eac04bef8ed0719bd91b3421be438085bd42b"
PRIOR_CANDIDATE_OUTPUT_MANIFEST_SHA256 = "8228cec38c9314574f56b4a9ae4df4523a4b9fa2165caa19a0f7a67091bf4ac7"
CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
MODEL_ID = "jcblaise/roberta-tagalog-large"
MODEL_REVISION = "acb6b204dfb1afdd7476eae5da234cbcf8899846"
TRANSFORMERS_VERSION = "5.22.1"
STAGE3_RUN_ID = "stage3_train_v2_20261123T054508Z_6c3a645b"
STAGE3_EPOCH = 2
LABEL_VOCAB_SIZE = 1916
LABEL_VOCAB_SHA256 = "bdd25157621dbefc05b1f312c297222f0a5291bf913f5139927b74e466f7e747"
STAGE2_PARENT_RUN_ID = "stage2_train_v2_20261119T034227Z_8562c670"
STAGE2_PARENT_SHA256 = "231d66eea531228bc7888689cd883ae692597c6c00aac70579e87368ea3e35fc"
STAGE2_SELECTION_SHA256 = "64cc845cc219baa476f42597fbf976d6eb22a9bd54ba4d7fd0470f237e8e6e25"
ENCODER_ASSET_MANIFEST_SHA256 = "880430de8db2a00b899ddb569370b5792834684f64d41987428a0b09c82f3bde"
ENCODER_ASSET_ALLOWLIST = (
    "config.json", "tokenizer_config.json", "special_tokens_map.json",
    "tokenizer.json", "vocab.json", "merges.txt",
)
EVALUATION_LABEL = "PRELIMINARY_SYNTHETIC_TUNING"
OUTPUT_METADATA_FIELDS = (
    "normalized_reference", "expected_gec_tags_json", "gold_gec_edits_json",
    "gec_edit_spans_json", "gec_edit_count", "gold_normalization_edits_json",
    "gec_tag_derivation", "parent_geg_tag", "parent_geg_tags_json",
    "parent_correction_tags_json", "parent_error_families_json",
)
TAG_ANALYSIS_NOTE = (
    "Gold GEC tags and edit metadata are retained for analysis. Predicted aligned-tag analysis is unsupported "
    "because the final-text inference artifact does not preserve an aligned predicted tag sequence."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_encoder_snapshot(source: Path, asset_manifest_path: Path):
    """Validate the exact pinned encoder snapshot used by the prior Stage 3 bundle."""
    import shutil
    import tempfile

    source = source.expanduser().resolve()
    asset_manifest_path = asset_manifest_path.expanduser().resolve()
    if not source.is_dir() or source.name != MODEL_REVISION or source.parent.name != "snapshots":
        raise ValueError("encoder snapshot path does not identify the pinned Hugging Face revision")
    if not asset_manifest_path.is_file() or sha256(asset_manifest_path) != ENCODER_ASSET_MANIFEST_SHA256:
        raise ValueError("pinned encoder asset manifest is missing or has a SHA mismatch")
    manifest = json.loads(asset_manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("assets_sha256")
    if (manifest.get("model_id") != MODEL_ID or manifest.get("revision") != MODEL_REVISION
            or not isinstance(expected, dict) or set(expected) != set(ENCODER_ASSET_ALLOWLIST)):
        raise ValueError("encoder asset manifest differs from the pinned runtime contract")
    if {p.name for p in source.iterdir() if p.is_file()} != set(ENCODER_ASSET_ALLOWLIST):
        raise ValueError("encoder snapshot contains missing or unexpected files")
    temporary = tempfile.TemporaryDirectory(prefix="filly_encoder_assets_")
    staged = Path(temporary.name) / "models--jcblaise--roberta-tagalog-large" / "snapshots" / MODEL_REVISION
    staged.mkdir(parents=True, exist_ok=False)
    try:
        for name in ENCODER_ASSET_ALLOWLIST:
            if sha256(source / name) != expected[name]:
                raise ValueError(f"pinned encoder asset SHA-256 mismatch: {name}")
            shutil.copyfile(source / name, staged / name)
        if {p.name for p in staged.iterdir() if p.is_file()} != set(ENCODER_ASSET_ALLOWLIST):
            raise ValueError("isolated encoder snapshot has an unexpected asset set")
        for name in ENCODER_ASSET_ALLOWLIST:
            if sha256(staged / name) != expected[name]:
                raise ValueError(f"staged encoder asset SHA-256 mismatch: {name}")
    except Exception:
        temporary.cleanup()
        raise
    return temporary, staged, sha256(asset_manifest_path)


def verify_checkpoint(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Stage 3 checkpoint does not exist: {path}")
    digest = sha256(path)
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"definitive Stage 3 checkpoint SHA-256 mismatch: expected {CHECKPOINT_SHA256}, found {digest}")
    if path.name != "epoch_002.pt":
        raise ValueError(f"definitive Stage 3 checkpoint must be named epoch_002.pt, found {path.name}")
    return digest


def load_parquet(path: Path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def _candidate_rows(candidate_path: Path, candidate_manifest_path: Path, prepared_path: Path):
    """Check candidate artifact bytes and exact row-by-row source alignment."""
    candidate_digest = sha256(candidate_path)
    manifest = json.loads(candidate_manifest_path.read_text(encoding="utf-8"))
    manifest_digest = manifest.get("candidate_output_sha256") or manifest.get("candidate_artifact_sha256")
    if manifest_digest != candidate_digest:
        raise ValueError("candidate Parquet SHA-256 does not match candidate manifest")
    if manifest.get("status") != "LOCAL_CANDIDATE_INPUTS_FROZEN":
        raise ValueError("candidate manifest does not certify a frozen local generation")
    if manifest.get("checkpoint_sha256") != CHECKPOINT_SHA256:
        raise ValueError("candidate manifest checkpoint SHA differs from the definitive Stage 3 model")
    if manifest.get("candidate_model_input_field") != "candidate_normalizer_output":
        raise ValueError("candidate manifest model-input field is not candidate_normalizer_output")
    if manifest.get("candidate_targets_are_model_input") is not False:
        raise ValueError("candidate targets must remain scoring-only")
    if manifest.get("gec_inference_performed_locally") is not False:
        raise ValueError("candidate generation manifest unexpectedly reports local GEC inference")
    if manifest.get("normalized_reference_is_scoring_only") is not True:
        raise ValueError("normalized_reference must be analysis-only")
    prepared_sha = (manifest.get("input_challenge_sha256") or manifest.get("input_prepared_challenge_sha256")
                    or manifest.get("expected_input_prepared_challenge_sha256"))
    if prepared_sha != CHALLENGE_INPUT_SHA256:
        raise ValueError("candidate manifest points to a different frozen challenge")
    prepared_digest = sha256(prepared_path)
    if prepared_digest != CHALLENGE_INPUT_SHA256:
        raise ValueError(f"frozen challenge input SHA mismatch: {prepared_digest}")
    prepared = load_parquet(prepared_path)
    candidates = load_parquet(candidate_path)
    validate_candidate_rows(prepared, candidates, manifest, candidate_digest, prepared_digest)
    return prepared, candidates, manifest, candidate_digest, prepared_digest


def validate_candidate_rows(prepared, candidates, manifest, candidate_digest, prepared_digest):
    """Validate a loaded long-form artifact without invoking a normalizer."""
    if len(prepared) != 8199:
        raise ValueError(f"expected 8199 frozen challenge rows, found {len(prepared)}")
    prepared_ids = [row.get("sample_id") for row in prepared]
    if len(set(prepared_ids)) != 8199 or any(not isinstance(x, str) for x in prepared_ids):
        raise ValueError("challenge sample IDs are missing or duplicated")
    order_hash = hashlib.sha256("".join(sample_id + "\n" for sample_id in prepared_ids).encode("utf-8")).hexdigest()
    if manifest.get("sample_id_order_sha256") != order_hash:
        raise ValueError("candidate manifest sample-ID order hash differs from frozen challenge")
    expected_fields = ("canonical_test_row_id", "primary_noise_type", "non_normalized_input", "grammar_target")
    reference = {row["sample_id"]: row for row in prepared}
    by_candidate: dict[str, list[dict]] = {}
    for row in candidates:
        name = row.get("candidate_name")
        if not isinstance(name, str) or not name:
            raise ValueError("candidate row has no candidate_name")
        if not isinstance(row.get("candidate_normalizer_output"), str):
            raise ValueError(f"candidate output missing for {name}/{row.get('sample_id')}")
        by_candidate.setdefault(name, []).append(row)
    expected_names = manifest.get("candidate_order") or manifest.get("candidate_names") or manifest.get("candidates")
    if isinstance(expected_names, list):
        expected_names = [x.get("name") if isinstance(x, dict) else x for x in expected_names]
        if set(expected_names) != set(by_candidate):
            raise ValueError("candidate names do not match candidate manifest")
    if not by_candidate:
        raise ValueError("candidate Parquet contains no candidates")
    if manifest.get("candidate_count") != len(by_candidate) or manifest.get("rows_per_candidate") != 8199:
        raise ValueError("candidate manifest counts differ from candidate Parquet")
    for name, group in by_candidate.items():
        if len(group) != 8199:
            raise ValueError(f"candidate {name} has {len(group)} rows; expected 8199")
        ids = [row.get("sample_id") for row in group]
        if ids != prepared_ids:
            raise ValueError(f"candidate {name} sample IDs/order differ from frozen challenge")
        for row in group:
            original = reference[row["sample_id"]]
            for field in expected_fields:
                if row.get(field) != original.get(field):
                    raise ValueError(f"candidate changed {field} at {name}/{row['sample_id']}")
    return True


def _validate_old_inference(old_path: Path, old_manifest_path: Path, prepared: list[dict]):
    if sha256(old_path) != OLD_INFERENCE_SHA256:
        raise ValueError("historical inference output SHA-256 mismatch")
    if sha256(old_manifest_path) != OLD_INFERENCE_MANIFEST_SHA256:
        raise ValueError("historical inference manifest SHA-256 mismatch")
    manifest = json.loads(old_manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("output_sha256") != OLD_INFERENCE_SHA256 or manifest.get("rows") != 8199
            or manifest.get("checkpoint_sha256") != CHECKPOINT_SHA256
            or manifest.get("selected_run_id") != STAGE3_RUN_ID or manifest.get("selected_epoch") != STAGE3_EPOCH
            or manifest.get("status") != "INFERENCE_COMPLETE"
            or manifest.get("precision") != "bfloat16"):
        raise ValueError("historical inference manifest does not certify the frozen 8,199-row output")
    rows = load_parquet(old_path)
    if len(rows) != 8199:
        raise ValueError("historical inference output row count mismatch")
    by_id = {row.get("sample_id"): row for row in rows}
    expected = {row["sample_id"]: row for row in prepared}
    if len(by_id) != 8199 or by_id.keys() != expected.keys():
        raise ValueError("historical inference IDs do not match frozen challenge")
    for sample_id, row in by_id.items():
        source = expected[sample_id]
        for field in ("non_normalized_input", "grammar_target", "primary_noise_type"):
            if row.get(field) != source.get(field):
                raise ValueError(f"historical inference changed {field} at {sample_id}")
        for field in ("non_normalized_gec_output", "normalized_gec_output"):
            if not isinstance(row.get(field), str):
                raise ValueError(f"historical baseline missing {field} at {sample_id}")
        for field in ("normalized_gec_input", "normalizer_output"):
            if not isinstance(row.get(field), str):
                raise ValueError(f"historical baseline missing {field} at {sample_id}")
        if row.get("normalized_gec_input") != row.get("normalizer_output"):
            raise ValueError(f"historical normalized input provenance mismatch at {sample_id}")
        if row.get("non_normalized_gec_input") != row.get("non_normalized_input"):
            raise ValueError(f"historical GEC-only input provenance mismatch at {sample_id}")
        if row.get("checkpoint_sha256") != CHECKPOINT_SHA256:
            raise ValueError(f"historical inference row checkpoint SHA mismatch at {sample_id}")
        if row.get("inference_precision") != "bfloat16":
            raise ValueError(f"historical inference row precision mismatch at {sample_id}")
        if row.get("inference_failed") or row.get("normalized_gec_error") or row.get("non_normalized_gec_error"):
            raise ValueError(f"historical baseline includes inference failure at {sample_id}")
    return rows


def _validate_prior_candidate_predictions(
    outputs_path: Path,
    output_manifest_path: Path,
    candidates_path: Path,
    candidate_manifest_path: Path,
    prepared_path: Path,
    prepared: list[dict],
):
    """Validate the completed four-candidate run before treating it as a cache."""
    expected_hashes = (
        (outputs_path, PRIOR_CANDIDATE_OUTPUT_SHA256, "prior candidate predictions"),
        (output_manifest_path, PRIOR_CANDIDATE_OUTPUT_MANIFEST_SHA256, "prior candidate prediction manifest"),
        (candidates_path, PRIOR_CANDIDATE_SHA256, "prior candidate inputs"),
        (candidate_manifest_path, PRIOR_CANDIDATE_MANIFEST_SHA256, "prior candidate input manifest"),
    )
    for path, expected, description in expected_hashes:
        if sha256(path) != expected:
            raise ValueError(f"{description} SHA-256 mismatch")

    prior_prepared, prior_candidates, prior_manifest, prior_candidate_digest, _ = _candidate_rows(
        candidates_path, candidate_manifest_path, prepared_path
    )
    if len(prior_prepared) != len(prepared) or [row["sample_id"] for row in prior_prepared] != [row["sample_id"] for row in prepared]:
        raise ValueError("prior candidate run uses a different frozen challenge order")
    output_manifest = json.loads(output_manifest_path.read_text(encoding="utf-8"))
    required_output_provenance = {
        "status": "CANDIDATE_INFERENCE_COMPLETE",
        "candidate_artifact_sha256": prior_candidate_digest,
        "challenge_sha256": CHALLENGE_INPUT_SHA256,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "checkpoint_run_id": STAGE3_RUN_ID,
        "checkpoint_epoch": STAGE3_EPOCH,
        "model_revision": MODEL_REVISION,
        "precision": "bfloat16",
        "output_sha256": PRIOR_CANDIDATE_OUTPUT_SHA256,
        "candidate_rows_total": 4 * 8199,
        "candidate_count": 4,
        "normalizer_invoked": False,
    }
    for key, expected in required_output_provenance.items():
        if output_manifest.get(key) != expected:
            raise ValueError(f"prior candidate output manifest has invalid {key}")
    output_rows = load_parquet(outputs_path)
    expected_by_identity = {
        (row["candidate_name"], row["sample_id"]): row for row in prior_candidates
    }
    if len(output_rows) != len(expected_by_identity):
        raise ValueError("prior candidate prediction row count mismatch")
    seen = set()
    prepared_by_id = {row["sample_id"]: row for row in prepared}
    for row in output_rows:
        identity = (row.get("candidate_name"), row.get("sample_id"))
        if identity in seen or identity not in expected_by_identity:
            raise ValueError("prior candidate predictions have missing, duplicate, or unexpected row identities")
        seen.add(identity)
        candidate = expected_by_identity[identity]
        source = prepared_by_id[identity[1]]
        if row.get("candidate_normalizer_output") != candidate.get("candidate_normalizer_output"):
            raise ValueError(f"prior candidate prediction changed normalized input at {identity[0]}/{identity[1]}")
        for key in ("non_normalized_input", "grammar_target", "primary_noise_type"):
            if row.get(key) != candidate.get(key) or row.get(key) != source.get(key):
                raise ValueError(f"prior candidate prediction changed {key} at {identity[0]}/{identity[1]}")
        if (row.get("candidate_sha256") != prior_candidate_digest
                or row.get("challenge_sha256") != CHALLENGE_INPUT_SHA256
                or row.get("checkpoint_sha256") != CHECKPOINT_SHA256
                or row.get("selected_run_id") != STAGE3_RUN_ID
                or row.get("selected_epoch") != STAGE3_EPOCH
                or row.get("model_revision") != MODEL_REVISION
                or row.get("inference_precision") != "bfloat16"
                or row.get("candidate_gec_error") is not None
                or not isinstance(row.get("candidate_gec_output"), str)):
            raise ValueError(f"prior candidate prediction provenance or output is invalid at {identity[0]}/{identity[1]}")
    return output_rows


def build_historical_prediction_cache(old_rows, prior_candidate_rows=()):
    """Index whole-input predictions only where all validated sources agree."""
    observed = {}
    for row in old_rows:
        for condition, input_field, output_field in (
            ("NORMALIZED_GEC", "normalized_gec_input", "normalized_gec_output"),
            ("NON_NORMALIZED_GEC", "non_normalized_gec_input", "non_normalized_gec_output"),
        ):
            input_text, output_text = row.get(input_field), row.get(output_field)
            if not isinstance(input_text, str) or not isinstance(output_text, str):
                continue
            outputs = observed.setdefault(input_text, {})
            outputs.setdefault(output_text, set()).add(condition)
    for row in prior_candidate_rows:
        input_text, output_text = row.get("candidate_normalizer_output"), row.get("candidate_gec_output")
        if isinstance(input_text, str) and isinstance(output_text, str):
            outputs = observed.setdefault(input_text, {})
            outputs.setdefault(output_text, set()).add("PRIOR_CANDIDATE_INFERENCE")
    cache, ambiguous = {}, 0
    for input_text, predictions in observed.items():
        if len(predictions) != 1:
            ambiguous += 1
            continue
        output_text, conditions = next(iter(predictions.items()))
        cache[input_text] = {"output": output_text, "conditions": tuple(sorted(conditions))}
    return cache, ambiguous


def historical_reuse_for_candidates(candidate_rows, history_cache):
    """Reuse only exact whole-row historical inputs with unambiguous outputs."""
    reusable = {}
    for row in candidate_rows:
        match = history_cache.get(row.get("candidate_normalizer_output"))
        if match is not None:
            reusable[(row["candidate_name"], row["sample_id"])] = match
    return reusable


def validate(args):
    prepared, candidates, manifest, digest, _ = _candidate_rows(
        Path(args.candidates), Path(args.candidate_manifest), Path(args.prepared)
    )
    old_rows = _validate_old_inference(Path(args.old_inference), Path(args.old_manifest), prepared)
    prior_rows = _validate_prior_candidate_predictions(
        Path(args.prior_candidate_outputs), Path(args.prior_candidate_output_manifest),
        Path(args.prior_candidates), Path(args.prior_candidate_manifest),
        Path(args.prepared), prepared,
    )
    names = sorted({row["candidate_name"] for row in candidates})
    result = {
        "status": "INPUTS_VALID", "evaluation_label": EVALUATION_LABEL,
        "rows_per_candidate": 8199, "candidate_count": len(names), "candidate_names": names,
        "candidate_rows_total": len(candidates), "candidate_artifact_sha256": digest,
        "challenge_sha256": CHALLENGE_INPUT_SHA256, "historical_rows": len(old_rows),
        "prior_candidate_prediction_rows": len(prior_rows),
        "checkpoint_sha256_expected": CHECKPOINT_SHA256,
        "selection_rule": manifest.get("selection_rule", "highest aggregate common-source F0.5"),
    }
    print(json.dumps(result, indent=2))
    return result


def make_layouts(candidate_rows):
    from app.services.gec import segment_sentences, tokenize_with_offsets
    layouts, text_tokens, row_sentences = {}, {}, {}
    for row in candidate_rows:
        key_row = (row["candidate_name"], row["sample_id"])
        value = row["candidate_normalizer_output"]
        layout = segment_sentences(value)
        layouts[key_row] = layout
        keys = []
        for sent in layout.sentences:
            tokens = tokenize_with_offsets(sent.text).tokens
            key = hashlib.sha256(sent.text.encode("utf-8")).hexdigest()
            if key in text_tokens and text_tokens[key][0] != sent.text:
                raise RuntimeError("SHA-256 collision in candidate input cache")
            text_tokens[key] = (sent.text, tokens)
            keys.append(key)
        row_sentences[key_row] = keys
    return layouts, text_tokens, row_sentences


def reconstruct_candidate_predictions(candidate_rows, layouts, row_sentences, done, reassemble, historical_reuse=None):
    """Map shared sentence-cache results back to every original candidate/sample pair."""
    historical_reuse = historical_reuse or {}
    restored = []
    for candidate in candidate_rows:
        identity = (candidate["candidate_name"], candidate["sample_id"])
        historical = historical_reuse.get(identity)
        if historical is not None:
            prediction = historical["output"]
            restored.append({
                **candidate, "candidate_gec_output": prediction, "candidate_gec_error": None,
                "candidate_gec_reused_historically": True,
                "candidate_gec_reuse_condition": "|".join(historical["conditions"]),
                "sentence_exact": prediction == candidate["grammar_target"],
            })
            continue
        layout = layouts[identity]
        sentence_keys = row_sentences[identity]
        texts, errors = [], []
        for sentence, key in zip(layout.sentences, sentence_keys):
            record = done.get(key)
            if record is None:
                errors.append("prediction missing")
                texts.append(sentence.text)
            else:
                if record.get("error"):
                    errors.append(record["error"])
                texts.append(record["output"])
        prediction = reassemble(texts, layout.gaps) if layout.sentences else candidate["candidate_normalizer_output"]
        restored.append({
            **candidate, "candidate_gec_output": None if errors else prediction,
            "candidate_gec_error": "; ".join(errors) if errors else None,
            "candidate_gec_reused_historically": False,
            "candidate_gec_reuse_condition": None,
            "sentence_exact": bool(not errors and prediction == candidate["grammar_target"]),
        })
    return restored


def candidate_output_record(candidate, provenance, prepared_metadata=None):
    """Build the frozen row-level output with gold analysis metadata retained."""
    reused = bool(candidate.get("candidate_gec_reused_historically"))
    record = {
        **candidate,
        "sample_id": candidate["sample_id"],
        "canonical_test_row_id": candidate["canonical_test_row_id"],
        "candidate_name": candidate["candidate_name"],
        "candidate_config_json": candidate.get("candidate_config_json"),
        "primary_noise_type": candidate["primary_noise_type"],
        "non_normalized_input": candidate["non_normalized_input"],
        "grammar_target": candidate["grammar_target"],
        "candidate_normalizer_output": candidate["candidate_normalizer_output"],
        "candidate_gec_output": candidate["candidate_gec_output"],
        "candidate_gec_error": candidate.get("candidate_gec_error"),
        "candidate_gec_reused_historically": reused,
        "candidate_gec_reuse_condition": candidate.get("candidate_gec_reuse_condition"),
        "candidate_gec_prediction_source": candidate.get("candidate_gec_reuse_condition") if reused else "STAGE3_CANDIDATE_INFERENCE",
        "sentence_exact": bool(candidate.get("sentence_exact")),
        "aligned_tag_analysis_supported": False,
        "tag_analysis_note": TAG_ANALYSIS_NOTE,
        **provenance,
    }
    prepared_metadata = prepared_metadata or {}
    for field in OUTPUT_METADATA_FIELDS:
        if field in candidate:
            record[field] = candidate[field]
        elif field in prepared_metadata:
            record[field] = prepared_metadata[field]
    return record


def _append_jsonl(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _is_oom(exc, torch):
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        "out of memory" in str(exc).lower() and ("cuda" in str(exc).lower() or isinstance(exc, RuntimeError))
    )


def infer(args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    prepared, candidate_rows, candidate_manifest, candidate_sha, challenge_sha = _candidate_rows(
        Path(args.candidates), Path(args.candidate_manifest), Path(args.prepared)
    )
    old_rows = _validate_old_inference(Path(args.old_inference), Path(args.old_manifest), prepared)
    prior_prediction_rows = _validate_prior_candidate_predictions(
        Path(args.prior_candidate_outputs), Path(args.prior_candidate_output_manifest),
        Path(args.prior_candidates), Path(args.prior_candidate_manifest),
        Path(args.prepared), prepared,
    )
    history_cache, ambiguous_history_inputs = build_historical_prediction_cache(old_rows, prior_prediction_rows)
    historical_reuse = historical_reuse_for_candidates(candidate_rows, history_cache)
    active_candidate_rows = [
        row for row in candidate_rows
        if (row["candidate_name"], row["sample_id"]) not in historical_reuse
    ]
    checkpoint = Path(args.checkpoint).resolve()
    model_hash = verify_checkpoint(checkpoint)
    import torch
    import transformers
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Colab inference")
    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(f"requires transformers=={TRANSFORMERS_VERSION}; found {transformers.__version__}")
    if args.precision == "auto":
        precision = "bfloat16" if torch.cuda.is_bf16_supported() else "float32"
    elif args.precision == "bfloat16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 requested but GPU does not support it")
        precision = "bfloat16"
    else:
        precision = "float32"
    if precision != "bfloat16":
        raise RuntimeError("validated historical and prior candidate cache outputs require BF16 inference provenance")
    amp_dtype = torch.bfloat16 if precision == "bfloat16" else None
    torch.manual_seed(20261123)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    os.environ["GECTOR_MODEL_PATH"] = str(checkpoint)
    os.environ["GECTOR_LOCAL_FILES_ONLY"] = "true"
    from app.services.gec import GECService, reassemble_sentences, _sanitize_predicted_labels

    encoder_temp, encoder_snapshot, encoder_manifest_sha = stage_encoder_snapshot(
        Path(args.encoder_snapshot_path), Path(args.encoder_asset_manifest_path)
    )
    try:
        service = GECService(
            checkpoint_path=checkpoint, device="cuda", lineage_dir=ROOT / "lineage",
            encoder_snapshot_path=encoder_snapshot,
            encoder_asset_manifest_path=Path(args.encoder_asset_manifest_path),
        )
        metadata = service.metadata
        if metadata.get("run_id") != STAGE3_RUN_ID or metadata.get("stage") != "stage3" or metadata.get("selected_epoch") != STAGE3_EPOCH:
            raise RuntimeError("loaded checkpoint metadata differs from definitive Stage 3 run")
        if metadata.get("parent_lineage_verified") is not True:
            raise RuntimeError("native checkpoint validator did not verify Stage 2 parent lineage")
        if (metadata.get("encoder_assets_verified") is not True
                or metadata.get("encoder_snapshot_revision") != MODEL_REVISION
                or metadata.get("encoder_asset_manifest_sha256") != encoder_manifest_sha):
            raise RuntimeError("native checkpoint loader did not verify pinned encoder assets")
        parent = metadata.get("stage2_parent") or {}
        if (parent.get("run_id") != STAGE2_PARENT_RUN_ID or parent.get("selected_epoch") != 1
                or parent.get("checkpoint_sha256") != STAGE2_PARENT_SHA256
                or parent.get("selection_result_sha256") != STAGE2_SELECTION_SHA256):
            raise RuntimeError("loaded Stage 2 parent identity differs from definitive selection")
        if metadata.get("label_vocab_size") != LABEL_VOCAB_SIZE or metadata.get("label_vocab_sha256") != LABEL_VOCAB_SHA256:
            raise RuntimeError("loaded checkpoint vocabulary differs from Stage 3 contract")
        if next(service.model.parameters()).dtype != torch.float32:
            raise RuntimeError("expected FP32 model weights; autocast precision is separately recorded")
        service.model.eval()

        layouts, text_tokens, row_sentences = make_layouts(active_candidate_rows)
        candidate_count = len({row["candidate_name"] for row in candidate_rows})
        total_rows = len(candidate_rows)
        reuse_by_candidate = Counter(identity[0] for identity in historical_reuse)
        prior_reuse_by_candidate = Counter(
            identity[0] for identity, match in historical_reuse.items()
            if "PRIOR_CANDIDATE_INFERENCE" in match["conditions"]
        )
        unique_candidate_texts = len({row["candidate_normalizer_output"] for row in candidate_rows})
        unmatched_candidate_texts = len({row["candidate_normalizer_output"] for row in active_candidate_rows})
        print(f"Evaluation label: {EVALUATION_LABEL}")
        print(f"Torch: {torch.__version__}; Transformers: {transformers.__version__}; PyArrow: {pa.__version__}")
        print(f"GPU: {torch.cuda.get_device_name(service.device)}; BF16 support: {torch.cuda.is_bf16_supported()}; selected precision: {precision}")
        print(f"Candidate rows: {total_rows}; candidate count: {candidate_count}; unique normalized input strings: {unique_candidate_texts}")
        print(f"Historical exact-output reuse: {len(historical_reuse)}/{total_rows} candidate rows; {unmatched_candidate_texts} unique full strings remain for Stage 3")
        print(f"Candidate SHA-256: {candidate_sha}; challenge SHA-256: {challenge_sha}; checkpoint SHA-256: {model_hash}")

        done = {}
        progress_path = Path(args.progress)
        if progress_path.exists():
            for line in progress_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if (record.get("candidate_sha256") != candidate_sha or record.get("checkpoint_sha256") != model_hash
                        or record.get("model_revision") != MODEL_REVISION or record.get("precision") != precision):
                    raise ValueError("progress file belongs to different candidate artifact/model/precision")
                done[record["sentence_sha256"]] = record
        for key, (text, tokens) in text_tokens.items():
            if not tokens and key not in done:
                record = {"sentence_sha256": key, "sentence_text": text, "tokens": [], "output": text,
                          "error": None, "candidate_sha256": candidate_sha, "checkpoint_sha256": model_hash,
                          "model_revision": MODEL_REVISION, "precision": precision, "batch_size": 0}
                _append_jsonl(progress_path, [record])
                done[key] = record
        pending = [(key, value[0], value[1]) for key, value in text_tokens.items()
                   if value[1] and (key not in done or done[key].get("error"))]
        initial_unique_sentence_forms = len(text_tokens)
        current_batch = max(1, int(args.batch_size))
        oom_retries = 0
        forward_attempts = 0
        forward_calls = 0
        start = time.perf_counter()

        def process(items, batch_size):
            nonlocal current_batch, oom_retries, forward_attempts, forward_calls
            try:
                context = torch.autocast(device_type="cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
                with context:
                    forward_attempts += len(items)
                    forward_calls += 1
                    predictions = service.predictor.predict([item[2] for item in items], batch_size=batch_size)
                records = []
                for (key, text, _tokens), prediction in zip(items, predictions):
                    try:
                        _, output, rejected = _sanitize_predicted_labels(text, prediction.labels)
                        error = None
                    except Exception as exc:
                        output, rejected, error = text, (), f"{type(exc).__name__}: {exc}"
                    records.append({
                        "sentence_sha256": key, "sentence_text": text, "output": output,
                        "labels": list(prediction.labels),
                        "rejected_predictions": [
                            {"token_index": x.token_index, "source_token": x.source_token,
                             "predicted_label": x.predicted_label, "effective_label": x.effective_label,
                             "reason": x.reason} for x in rejected
                        ],
                        "error": error, "candidate_sha256": candidate_sha, "checkpoint_sha256": model_hash,
                        "model_revision": MODEL_REVISION, "precision": precision, "batch_size": batch_size,
                    })
                _append_jsonl(progress_path, records)
                done.update({x["sentence_sha256"]: x for x in records})
            except Exception as exc:
                if _is_oom(exc, torch):
                    torch.cuda.empty_cache()
                    oom_retries += 1
                    if batch_size > 1:
                        current_batch = max(1, batch_size // 2)
                        process(items, current_batch)
                        return
                if len(items) > 1:
                    midpoint = len(items) // 2
                    process(items[:midpoint], max(1, min(batch_size, midpoint)))
                    process(items[midpoint:], max(1, min(batch_size, len(items) - midpoint)))
                    return
                key, text, tokens = items[0]
                record = {"sentence_sha256": key, "sentence_text": text, "tokens": list(tokens),
                          "output": text, "error": f"{type(exc).__name__}: {exc}",
                          "candidate_sha256": candidate_sha, "checkpoint_sha256": model_hash,
                          "model_revision": MODEL_REVISION, "precision": precision, "batch_size": 1}
                _append_jsonl(progress_path, [record])
                done[key] = record

        index = 0
        while index < len(pending):
            batch = pending[index:index + current_batch]
            process(batch, current_batch)
            index += max(1, sum(item[0] in done for item in batch))
            if index % 512 == 0 or index >= len(pending):
                print(f"Stage 3 unique sentence inputs: {len(done)}/{initial_unique_sentence_forms}; batch={current_batch}; OOM retries={oom_retries}", flush=True)

        restored = reconstruct_candidate_predictions(
            candidate_rows, layouts, row_sentences, done, reassemble_sentences, historical_reuse
        )
        provenance = {
            "candidate_sha256": candidate_sha, "challenge_sha256": challenge_sha,
            "checkpoint_sha256": model_hash, "model_revision": MODEL_REVISION,
            "selected_run_id": STAGE3_RUN_ID, "selected_epoch": STAGE3_EPOCH,
            "inference_precision": precision, "evaluation_label": EVALUATION_LABEL,
        }
        prepared_by_id = {row["sample_id"]: row for row in prepared}
        out_rows = [
            candidate_output_record(candidate, provenance, prepared_by_id[candidate["sample_id"]])
            for candidate in restored
        ]
        if len(out_rows) != total_rows:
            raise ValueError("candidate output row count mismatch")
        if any(row["candidate_gec_error"] or row["candidate_gec_output"] is None for row in out_rows):
            raise RuntimeError("candidate inference has failed rows; refusing to write scored-ready output")
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(out_rows), output, compression="zstd")
        stats = {
            "status": "CANDIDATE_INFERENCE_COMPLETE", "evaluation_label": EVALUATION_LABEL,
            "rows_per_candidate": 8199, "candidate_count": candidate_count, "candidate_rows_total": total_rows,
            "unique_normalized_input_strings": unique_candidate_texts,
            "historically_reused_candidate_rows": len(historical_reuse),
            "historically_reused_rows_by_candidate": dict(reuse_by_candidate),
            "prior_candidate_prediction_reuse_rows": sum(prior_reuse_by_candidate.values()),
            "prior_candidate_prediction_reuse_rows_by_candidate": dict(prior_reuse_by_candidate),
            "validated_prior_candidate_prediction_rows": len(prior_prediction_rows),
            "historical_unambiguous_input_string_count": len(history_cache),
            "historical_ambiguous_input_string_count": ambiguous_history_inputs,
            "candidate_rows_requiring_stage3": len(active_candidate_rows),
            "unique_candidate_strings_requiring_stage3": unmatched_candidate_texts,
            "unique_stage3_sentence_inputs": len(text_tokens),
            "unique_nonempty_stage3_sentence_inputs": sum(bool(value[1]) for value in text_tokens.values()),
            "deduplication_savings_candidate_input_strings": total_rows - unique_candidate_texts,
            "deduplication_savings_sentence_inputs": sum(len(layout.sentences) for layout in layouts.values()) - sum(bool(v[1]) for v in text_tokens.values()),
            "stage3_forward_sentence_inputs": sum(bool(value[1]) for value in text_tokens.values()),
            "stage3_forward_sentence_input_attempts": forward_attempts, "stage3_forward_batch_calls": forward_calls,
            "oom_retries": oom_retries,
            "initial_batch_size": args.batch_size, "final_batch_size": current_batch,
            "candidate_artifact_sha256": candidate_sha, "challenge_sha256": challenge_sha,
            "checkpoint_sha256": model_hash, "checkpoint_run_id": STAGE3_RUN_ID,
            "checkpoint_epoch": STAGE3_EPOCH, "model_revision": MODEL_REVISION,
            "encoder_asset_manifest_sha256": encoder_manifest_sha,
            "gpu": torch.cuda.get_device_name(service.device), "torch_version": torch.__version__,
            "transformers_version": transformers.__version__, "pyarrow_version": pa.__version__,
            "precision": precision, "output_sha256": sha256(output), "output_path": str(output),
            "aligned_tag_analysis_supported": False,
            "tag_analysis_note": TAG_ANALYSIS_NOTE,
            "completed_utc": datetime.now(timezone.utc).isoformat(), "runtime_seconds": time.perf_counter() - start,
            "normalizer_invoked": False,
        }
        Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
        Path(args.manifest).write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(json.dumps(stats, indent=2))
    finally:
        encoder_temp.cleanup()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    def add_inputs(p):
        p.add_argument("--candidates", required=True)
        p.add_argument("--candidate-manifest", required=True)
        p.add_argument("--prepared", required=True)
        p.add_argument("--old-inference", required=True)
        p.add_argument("--old-manifest", required=True)
        p.add_argument("--prior-candidate-outputs", required=True)
        p.add_argument("--prior-candidate-output-manifest", required=True)
        p.add_argument("--prior-candidates", required=True)
        p.add_argument("--prior-candidate-manifest", required=True)
    v = sub.add_parser("validate")
    add_inputs(v)
    v.set_defaults(func=validate)
    i = sub.add_parser("infer")
    add_inputs(i)
    i.add_argument("--checkpoint", required=True)
    i.add_argument("--encoder-snapshot-path", required=True)
    i.add_argument("--encoder-asset-manifest-path", default=str(ROOT / "tokenizer_reference" / "asset_sha256.json"))
    i.add_argument("--output", required=True)
    i.add_argument("--progress", required=True)
    i.add_argument("--manifest", required=True)
    i.add_argument("--batch-size", type=int, default=64)
    i.add_argument("--precision", choices=("auto", "float32", "bfloat16"), default="auto")
    i.set_defaults(func=infer)
    return parser


def main():
    args = build_parser().parse_args()
    if getattr(args, "batch_size", 1) < 1:
        raise SystemExit("--batch-size must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
