"""Create a one-time expected-hash inventory for the Antigravity handoff."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[5]
OUT = HERE / "ANTIGRAVITY_FINAL_EVALUATION_EXPECTED_HASHES.json"
COMBO = REPO / "Filly/reports/evaluation/combined_manual_extension"
AUTH = HERE / "authoritative"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def location(path: Path) -> str:
    path = path.resolve()
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def add(entries: list[dict[str, object]], path: Path, role: str,
        expected: str | None = None) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = digest(path)
    if expected is not None and actual != expected:
        raise ValueError(f"pinned hash mismatch for {path}: {actual} != {expected}")
    name = location(path)
    if any(e["path"] == name for e in entries):
        return
    entries.append({"path": name, "sha256": actual, "bytes": path.stat().st_size, "role": role})


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUT}")

    authoritative = json.loads((AUTH / "authoritative_hashes.json").read_text(encoding="utf-8-sig"))
    supplemental = json.loads((AUTH / "supplemental_authoritative_hashes.json").read_text(encoding="utf-8-sig"))
    if len(authoritative) != 52:
        raise ValueError(f"expected exactly 52 authoritative files, found {len(authoritative)}")

    entries: list[dict[str, object]] = []
    for rel, expected in authoritative.items():
        add(entries, AUTH / rel, "authoritative result or source", expected)
    for rel, expected in supplemental.items():
        add(entries, AUTH / rel, "supplemental authoritative limitation/coverage", expected)

    # Primary inputs, source provenance, and model-facing artifacts.
    downloads = Path.home() / "Downloads"
    primary = [
        (downloads / "Filly Dataset.xlsx", "original workbook source", "242d2789888fd284ff05dcf4b43ab44ec0ab7bb3986bcfaaefac3b78e9eb356b"),
        (COMBO / "adapter_v3/Filly_Dataset_GEC_Positive_Adapted.xlsx", "adapted manual source workbook", "d70d1d45ae71ae169112d98f6b7772638bc328e4ac1aa98e06f6930e669799ef"),
        (COMBO / "adapter_v3/filly_manual_gec_positive_adapted.parquet", "adapted manual source rows", "88997b7a8aff7ad58f9d207164f2cf55738478cbc862d6f79259741484aaa48b"),
        (COMBO / "adapter_v3/combined_evaluation_dataset.parquet", "frozen combined evaluation dataset", "fd3f72cb8bec6c4b05aa190ff9d548165bface1714051af6493150aaf8166176"),
        (COMBO / "adapter_v3/candidate_d_normalized_inputs.parquet", "frozen Candidate D output", "fd3f72cb8bec6c4b05aa190ff9d548165bface1714051af6493150aaf8166176"),
        (COMBO / "adapter_v3/local_evaluation_gold.parquet", "local gold separated from model input", "fd3f72cb8bec6c4b05aa190ff9d548165bface1714051af6493150aaf8166176"),
        (COMBO / "adapter_v3/local_dataset_and_inference_inputs_manifest.json", "source/count/schema manifest", None),
        (COMBO / "adapter_v3/manual_extension_tag_alignment_reassessment_v2.csv", "frozen manual-reference sidecar", "9a9b4d699a9a19305699c75473aad2d557ff24cfe5fe6fdfcabe3a35964852f7"),
        (COMBO / "adapter_v3/manual_extension_data_quality_audit.json", "manual-source quality audit", None),
        (COMBO / "adapter_v3/manual_extension_leakage_audit.csv", "bounded source-overlap audit", None),
        (COMBO / "adapter_v3/manual_extension_tag_audit.csv", "manual tag audit", None),
        (COMBO / "adapter_v4/gec_inference_inputs.parquet", "gold-free four-column inference input", "0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35"),
        (downloads / "stage3_predictions.parquet", "v5-run prediction artifact", "8a6b70923f63c581cc0c547eddd1f9757a334073763a51b5dfaa4404a7d07b77"),
        (downloads / "gec_inference_manifest.json", "inference run manifest", "027ae5959fd91d3c7b90df4d229998289fc05dbc7b35ebe24623610bf0c1892b"),
        (COMBO / "adapter_v5/filly_gec_inference_only_bundle.zip", "v5 inference package", "a5fdb5f6d11b90dc22ae9dcd0f059fa294934410223dde4f3fe514ea3fca1321"),
        (COMBO / "adapter_v5/FILLY_GEC_INFERENCE_ONLY_v5.ipynb", "v5 Colab notebook", "c5e254b736a8c91ee5cc006996810dd0381ee2f7d3e2f10bea2ffc2d8bdeb630"),
        (COMBO / "adapter_v5/ANTIGRAVITY_V5_EXPECTED_HASHES.json", "v5 asset and bundle pins", None),
        (COMBO / "adapter_v5/ANTIGRAVITY_V5_PACKAGING_REVIEW.md", "independent v5 package verdict", None),
        (COMBO / "adapter_v5/v5_build_verification.json", "v5 fresh-extraction verification", None),
        (COMBO / "adapter_v5/test_v5_bundle.py", "v5 package validation source", None),
        (COMBO / "adapter_v5/build_v5.py", "v5 package builder source", None),
    ]
    for path, role, expected in primary:
        add(entries, path, role, expected)

    # Canonical frozen encoder snapshot, the same six files and manifest embedded in v5.
    encoder = REPO / "Filly/reports/mock_defense_colab_eval_20261119/tokenizer_reference"
    encoder_pins = {
        "asset_sha256.json": "880430de8db2a00b899ddb569370b5792834684f64d41987428a0b09c82f3bde",
        "config.json": "a42c8a4bb706380fbedcf43011ec251b7a58c8813a253b82519ddc1dba2ca9c8",
        "merges.txt": "59c36608e829462775c973a147031e06fa114e7e770d13aec29b5e5bd9d24941",
        "special_tokens_map.json": "c611b1f7d416eb001ee4f293d903ea8c88e703463f1d403f1866a0352743fd00",
        "tokenizer.json": "cabd3923e6ea36f893a795cb969cf8b5ea46a8dde52f3a18732353fb88c22b73",
        "tokenizer_config.json": "ce9d55aa41f019c341fa67a0135192816078cea8c1559e80d6037095bf9f3cad",
        "vocab.json": "1f0873d47572ac985178c802762781b0f602e55e66a5dfd32e852d8599a3438a",
    }
    for name, expected in encoder_pins.items():
        add(entries, encoder / name, "canonical frozen v5 encoder snapshot", expected)

    # Scoring, statistics, corrected outputs, source risks, and review records.
    extra = [
        (AUTH / "authoritative_hashes.json", "52-entry authoritative file-hash manifest", None),
        (AUTH / "supplemental_authoritative_hashes.json", "supplemental coverage/limitations hash manifest", None),
        (HERE / "provenance_gate.json", "validated provenance gate", "9a1cd94e388e97f8dcc9b4a6a750a554f298df53954bd4f5b3f6427854c299d7"),
        (HERE / "scoring_work/score_final_results_optimized.py", "final scorer source", "cd38407b3595c93b6b4939165272bedc21eb417ffc36fe926ac6e863eb688afe"),
        (HERE / "statistics_work/analyze_results.py", "statistics and table generator", None),
        (HERE / "statistics_work/final/statistical_analysis.json", "paired/ANOVA/Kruskal results", "310bc6c7931745ad9af0fc736824a69b8e0a7d3675bea829c54f092b6cdaf328"),
        (HERE / "statistics_work/final/statistics_provenance.json", "statistics provenance", None),
        (HERE / "score_outputs/evaluation_manifest.json", "scoring provenance manifest", None),
        (HERE / "score_outputs/aggregate_metrics.csv", "26-row aggregate output", "a791f9d05886de9a1e9516b339e76b5436f4391a66808fc63b5e194c16a2dda1"),
        (HERE / "score_outputs/paired_row_metrics.parquet", "paired scored rows", "617a394a678f8b30d72e7d47b351668c022cb6259e86ce206b32419b8ee665a2"),
        (HERE / "score_outputs/row_level_condition_scores.parquet", "row-level scores and alignments", "e1ded04c8aecb269a9013962b5531ed09621182cc64a35776811d8e9367c65bd"),
        (HERE / "INDEPENDENT_RECOMPUTATION_REVIEW.md", "independent raw-row recomputation record", None),
        (HERE / "runtime_sample_coverage.py", "runtime sample-coverage calculator", None),
        (HERE / "runtime_registered_sample_coverage.json", "runtime registered-sample and edit coverage", "e31007ea01319efcb82d41b28eb73c681b4d3f2ae803bcf31eb5fff9723c0e34"),
        (HERE / "corrected_tag_coverage_v2.csv", "corrected reference/runtime coverage output", "1149c2c0c03d4dc8971a904936f9afe9210064c47441f4b8e712f559eb109fbf"),
        (HERE / "table_05_corrected.csv", "percentage-point-corrected Table 5", "c2b9b3c66e37cc12b0818b735c0cec91858ff7b19ff66959a435588922113351"),
        (HERE / "registered_tag_metrics_with_incidence.csv", "registered tag edit and sentence incidence", "fc91916f470a50b6e38a1e87e2fe8af0919cb378af19bf2d93066fb3d7ab95c6"),
        (HERE / "registered_tag_metrics_final.csv", "deduplicated canonical tag metrics", "dbe4e0d7fb2069448d8fc6423f9ecafc017dfdc3e3a6413300de798832a1c104"),
        (HERE / "gec_family_metrics_final.csv", "deduplicated methodology-family metrics", "018b214d817126fa0fbba6389056f3d34511fc86d7bd6cd7097513e10182a21e"),
        (HERE / "deduplicated_metrics_manifest.json", "deduplication provenance", None),
        (HERE / "FINAL_RESULT_ARTIFACT_INDEX.md", "preserved results index", None),
        (AUTH / "evaluation_limitations.json", "limitations and source-risk declarations", None),
        (HERE / "ANTIGRAVITY_FINAL_EVALUATION_PACKET.md", "this final reproducibility packet", None),
        (HERE / "FRESH_ADVERSARIAL_REVIEW_RECORD.md", "fresh final adversary verdict record", None),
        (HERE / "FINAL_RESULT_ARTIFACT_INDEX_ADDENDUM_20261126.md", "additive artifact-index classification", None),
        (HERE / "build_antigravity_final_packet_hashes.py", "hash inventory builder", None),
        (HERE / "verify_antigravity_final_packet.py", "read-only hash verifier", None),
        (REPO / "Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/src/filly_gec/tagging/align.py", "frozen Stage 3 aligner", "b9fb083ac25a5fc02aab280fdcf8f1366dfdce2220c6a5baa18afdb3dd21bf25"),
        (REPO / "Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/src/filly_gec/tagging/balarila_registry.py", "frozen tag registry", "ed74685cfaa1f9dc52a111ca125e547c37edbb164c9812034138a80d1c414bcf"),
        (REPO / "Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/src/filly_gec/evaluation/edit_metrics.py", "frozen operation edit scorer", "0359adb921904a355795702d9a2c74d8d7a1ca00582e644cd3bdb3982e46e8e4"),
        (REPO / "Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/src/filly_gec/tagging/tokenizer.py", "frozen scoring tokenizer", "97780941048728aa165a0b2f28f6bb50405000503238ff044d6ff170f88e146e"),
    ]
    for path, role, expected in extra:
        add(entries, path, role, expected)

    pins = {
        "candidate": "candidate_D_maximal_curated_one_total_per_sentence",
        "input_sha256": "0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35",
        "gold_sha256": "fd3f72cb8bec6c4b05aa190ff9d548165bface1714051af6493150aaf8166176",
        "prediction_sha256": "8a6b70923f63c581cc0c547eddd1f9757a334073763a51b5dfaa4404a7d07b77",
        "prediction_manifest_sha256": "027ae5959fd91d3c7b90df4d229998289fc05dbc7b35ebe24623610bf0c1892b",
        "v5_zip_sha256": "a5fdb5f6d11b90dc22ae9dcd0f059fa294934410223dde4f3fe514ea3fca1321",
        "v5_notebook_sha256": "c5e254b736a8c91ee5cc006996810dd0381ee2f7d3e2f10bea2ffc2d8bdeb630",
        "checkpoint_sha256": "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449",
        "model_revision": "acb6b204dfb1afdd7476eae5da234cbcf8899846",
        "encoder_manifest_sha256": "880430de8db2a00b899ddb569370b5792834684f64d41987428a0b09c82f3bde",
        "independent_reviewer_verdict": "FILLY_FINAL_EVALUATION_VALID",
        "v5_bundle_verdict": "FILLY_COMBINED_EVAL_V5_BUNDLE_VALID",
    }
    document = {
        "schema": "filly-antigravity-final-evaluation-hashes-v1",
        "created_utc_date": "2026-11-26",
        "verdict": "FILLY_FINAL_EVALUATION_VALID",
        "authoritative_file_count": len(authoritative),
        "supplemental_authoritative_file_count": len(supplemental),
        "pins": pins,
        "corpus": {
            "PRELIMINARY_SYNTHETIC_TUNING": 8199,
            "FILLY_MANUAL_GEC_POSITIVE_EXTENSION": 900,
            "POOLED_COMBINED": 9099,
            "NORM_predictions": 9099,
            "RAW_predictions": 9099,
            "prediction_rows": 18198,
        },
        "authoritative_hashes": authoritative,
        "supplemental_authoritative_hashes": supplemental,
        "entries": sorted(entries, key=lambda e: str(e["path"]).casefold()),
    }
    with OUT.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(document, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"wrote {OUT.name}: {len(authoritative)} authoritative + {len(supplemental)} supplemental + {len(entries)} pinned files")


if __name__ == "__main__":
    main()
