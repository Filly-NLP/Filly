"""GPU-only runner that unions short-token and confidence prediction caches."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

_BUNDLED_BASE = Path(__file__).resolve().parent / "inference_runner.py"
if not _BUNDLED_BASE.is_file():
    _BASE_SOURCE = Path(__file__).resolve().parents[1] / "confidence_sweep" / "colab_bundle_src"
    sys.path.insert(0, str(_BASE_SOURCE))
else:
    sys.path.insert(0, str(_BUNDLED_BASE.parent))
import inference_runner as base

CONFIDENCE_CACHE = {
    "outputs": "confidence_prior_candidate_gec_outputs.parquet",
    "output_manifest": "confidence_prior_candidate_gec_inference_manifest.json",
    "candidates": "confidence_prior_candidate_normalizer_inputs.parquet",
    "candidate_manifest": "confidence_prior_candidate_normalizer_manifest.json",
    "hashes": {
        "outputs": "9884d7ba9fd21f293cd8dcb5eb1dcd82351a472ddd92937c8ca61de5c4dc27cd",
        "output_manifest": "0176bb69d54d988417a95d7254afce4bb7188487b266acdc7d2682ff9c1ce886",
        "candidates": "b4e272fc43553f8d2e8588f5979ad9919a66cf3bbf72c30b653ea626dea44ccb",
        "candidate_manifest": "86fb15055f4fca6464e01b9b8f3472ddc94ef5d74ffe42466e2f41ffe7241789",
    },
}

_base_validate_prior = getattr(base, "_ONE_SHOT_ORIGINAL_PRIOR_VALIDATOR",
                               base._validate_prior_candidate_predictions)
base._ONE_SHOT_ORIGINAL_PRIOR_VALIDATOR = _base_validate_prior
_base_prior_constants = {
    "PRIOR_CANDIDATE_OUTPUT_SHA256": base.PRIOR_CANDIDATE_OUTPUT_SHA256,
    "PRIOR_CANDIDATE_OUTPUT_MANIFEST_SHA256": base.PRIOR_CANDIDATE_OUTPUT_MANIFEST_SHA256,
    "PRIOR_CANDIDATE_SHA256": base.PRIOR_CANDIDATE_SHA256,
    "PRIOR_CANDIDATE_MANIFEST_SHA256": base.PRIOR_CANDIDATE_MANIFEST_SHA256,
}
_source_counts = {}


def _confidence_cache_paths(args):
    root = Path(args.confidence_cache_root)
    paths = [root / CONFIDENCE_CACHE[key] for key in ("outputs", "output_manifest", "candidates", "candidate_manifest")]
    if not paths[0].is_file():
        paths[0] = root / "candidate_gec_outputs.parquet"
    if not paths[1].is_file():
        paths[1] = root / "candidate_gec_inference_manifest.json"
    candidate_root = root.parents[2] / "candidate_run_03" if root.name == "b4e272fc4355" else root
    if not paths[2].is_file():
        paths[2] = candidate_root / "candidate_normalizer_inputs.parquet"
    if not paths[3].is_file():
        paths[3] = candidate_root / "candidate_normalizer_manifest.json"
    return tuple(paths)


def _combined_prior_predictions(outputs_path, output_manifest_path, candidates_path,
                                candidate_manifest_path, prepared_path, prepared):
    short_rows = _base_validate_prior(outputs_path, output_manifest_path, candidates_path,
                                     candidate_manifest_path, prepared_path, prepared)
    confidence_paths = _confidence_cache_paths(_ACTIVE_ARGS)
    for constant, value in zip(_base_prior_constants, CONFIDENCE_CACHE["hashes"].values()):
        setattr(base, constant, value)
    try:
        confidence_rows = _base_validate_prior(*confidence_paths, prepared_path, prepared)
    finally:
        for constant, value in _base_prior_constants.items():
            setattr(base, constant, value)
    _source_counts.update({"validated_short_token_prediction_rows": len(short_rows),
                           "validated_confidence_prediction_rows": len(confidence_rows),
                           "validated_prior_prediction_rows_total": len(short_rows) + len(confidence_rows),
                           "confidence_cache_hashes": CONFIDENCE_CACHE["hashes"]})
    return short_rows + confidence_rows


def project_inputs(candidate_path: Path, candidate_manifest_path: Path, prepared_path: Path,
                   old_outputs: Path, old_manifest: Path, short_outputs: Path,
                   short_output_manifest: Path, short_candidates: Path,
                   short_candidate_manifest: Path, confidence_cache_root: Path) -> dict:
    """Validate cache sources and freeze exact reuse/unresolved Stage 3 counts."""
    global _ACTIVE_ARGS
    _ACTIVE_ARGS = argparse.Namespace(confidence_cache_root=str(confidence_cache_root))
    prepared, candidates, manifest, digest, _ = base._candidate_rows(candidate_path, candidate_manifest_path, prepared_path)
    old_rows = base._validate_old_inference(old_outputs, old_manifest, prepared)
    prior_rows = _combined_prior_predictions(short_outputs, short_output_manifest, short_candidates,
                                             short_candidate_manifest, prepared_path, prepared)
    cache, ambiguous = base.build_historical_prediction_cache(old_rows, prior_rows)
    reusable = base.historical_reuse_for_candidates(candidates, cache)
    unresolved = [row for row in candidates if (row["candidate_name"], row["sample_id"]) not in reusable]
    unique_strings = {row["candidate_normalizer_output"] for row in unresolved}
    _layouts, sentence_forms, _row_sentences = base.make_layouts(unresolved)
    reusable_by_candidate = Counter(identity[0] for identity in reusable)
    unresolved_by_candidate = Counter(row["candidate_name"] for row in unresolved)
    candidate_a_name = "candidate_A_reviewed_curated_strong"
    candidate_a_unresolved = [row for row in unresolved if row["candidate_name"] == candidate_a_name]
    _a_layouts, a_sentence_forms, _a_row_sentences = base.make_layouts(candidate_a_unresolved)
    return {
        "candidate_artifact_sha256": digest,
        "candidate_rows": len(candidates),
        "candidate_count": len({row["candidate_name"] for row in candidates}),
        "reusable_rows": len(reusable),
        "unresolved_rows": len(unresolved),
        "reusable_rows_by_candidate": dict(sorted(reusable_by_candidate.items())),
        "unresolved_rows_by_candidate": dict(sorted(unresolved_by_candidate.items())),
        "candidate_A_reusable_rows": reusable_by_candidate.get(candidate_a_name, 0),
        "candidate_A_unresolved_rows": unresolved_by_candidate.get(candidate_a_name, 0),
        "candidate_A_unresolved_unique_full_strings": len({row["candidate_normalizer_output"] for row in candidate_a_unresolved}),
        "candidate_A_unresolved_sentence_forms": len(a_sentence_forms),
        "candidate_A_stage3_sentence_inputs_without_cross_candidate_dedup": sum(bool(tokens) for _text, tokens in a_sentence_forms.values()),
        "unique_unresolved_full_strings": len(unique_strings),
        "expected_unique_unresolved_sentence_forms": len(sentence_forms),
        "expected_stage3_forward_sentence_inputs": sum(bool(tokens) for _text, tokens in sentence_forms.values()),
        "ambiguous_or_conflicting_full_strings_excluded": ambiguous,
        **_source_counts,
    }


base._validate_prior_candidate_predictions = _combined_prior_predictions


def _add_inputs(parser):
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--candidate-manifest", required=True)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--old-inference", required=True)
    parser.add_argument("--old-manifest", required=True)
    parser.add_argument("--prior-candidate-outputs", required=True)
    parser.add_argument("--prior-candidate-output-manifest", required=True)
    parser.add_argument("--prior-candidates", required=True)
    parser.add_argument("--prior-candidate-manifest", required=True)
    parser.add_argument("--confidence-cache-root", required=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    _add_inputs(validate)
    validate.set_defaults(func=base.validate)
    infer = sub.add_parser("infer")
    _add_inputs(infer)
    infer.add_argument("--checkpoint", required=True)
    infer.add_argument("--encoder-snapshot-path", required=True)
    infer.add_argument("--encoder-asset-manifest-path", default=str(base.ROOT / "tokenizer_reference" / "asset_sha256.json"))
    infer.add_argument("--output", required=True)
    infer.add_argument("--progress", required=True)
    infer.add_argument("--manifest", required=True)
    infer.add_argument("--batch-size", type=int, default=64)
    infer.add_argument("--precision", choices=("auto", "float32", "bfloat16"), default="auto")
    infer.set_defaults(func=base.infer)
    return parser


_ACTIVE_ARGS = None


def main():
    global _ACTIVE_ARGS
    args = build_parser().parse_args()
    _ACTIVE_ARGS = args
    if getattr(args, "batch_size", 1) < 1:
        raise SystemExit("--batch-size must be positive")
    result = args.func(args)
    if args.command == "infer" and _source_counts:
        path = Path(args.manifest)
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["validated_prior_cache_sources"] = _source_counts
        payload["normalizer_invoked"] = False
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
