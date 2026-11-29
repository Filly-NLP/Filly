"""Compare production GEC output with the frozen canonical Stage 3 wrapper."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PRODUCTION = ROOT / "stage3_dev_production_gec_predictions.json"
CANONICAL = ROOT / "stage3_dev_canonical_gec_predictions.json"
INPUTS = ROOT / "stage3_dev_bounded_gec_parity_inputs.json"
SUMMARY = ROOT / "stage3_dev_gec_parity_summary.json"
REPORT = ROOT / "STAGE3_GEC_PARITY_REVIEW.md"


def compare_plan(left: dict, right: dict) -> dict[str, object]:
    lpasses = left["passes"]
    rpasses = right["passes"]
    if len(lpasses) != len(rpasses):
        return {
            "pass_count_equal": False,
            "pass_count_production": len(lpasses),
            "pass_count_canonical": len(rpasses),
            "input_text_equal": False,
            "tokenization_equal": False,
            "labels_equal": False,
            "pass_outputs_equal": False,
            "final_output_equal": left["corrected_text"] == right["corrected_text"],
        }
    input_equal = all(a["input_text"] == b["input_text"] for a, b in zip(lpasses, rpasses))
    tokenization_equal = all(
        a["input_tokens"] == b["input_tokens"]
        and a["output_tokens"] == b["output_tokens"]
        for a, b in zip(lpasses, rpasses)
    )
    labels_equal = all(a["labels"] == b["labels"] for a, b in zip(lpasses, rpasses))
    pass_outputs_equal = all(
        a["output_text"] == b["output_text"] for a, b in zip(lpasses, rpasses)
    )
    return {
        "pass_count_equal": True,
        "pass_count_production": len(lpasses),
        "pass_count_canonical": len(rpasses),
        "input_text_equal": input_equal,
        "tokenization_equal": tokenization_equal,
        "labels_equal": labels_equal,
        "pass_outputs_equal": pass_outputs_equal,
        "final_output_equal": left["corrected_text"] == right["corrected_text"],
    }


def main() -> None:
    production = json.loads(PRODUCTION.read_text(encoding="utf-8"))
    canonical = json.loads(CANONICAL.read_text(encoding="utf-8"))
    source = json.loads(INPUTS.read_text(encoding="utf-8"))
    for label, result in (("production", production), ("canonical", canonical)):
        if (result.get("status") != "REAL_STAGE3_GEC_PARITY_ENGINE_COMPLETE"
                or result.get("engine") != label
                or result.get("checkpoint_sha256") != production.get("checkpoint_sha256")
                or result.get("test_v2_accessed") is not False):
            raise ValueError(f"invalid or mismatched {label} GEC result receipt")
    prod_by_id = {row["pair_id"]: row for row in production["examples"]}
    canon_by_id = {row["pair_id"]: row for row in canonical["examples"]}
    if set(prod_by_id) != set(canon_by_id) or len(prod_by_id) != 10:
        raise ValueError("production and canonical runs do not contain the same 10 rows")

    comparisons = []
    for input_row in source["examples"]:
        pair_id = input_row["pair_id"]
        left = prod_by_id[pair_id]
        right = canon_by_id[pair_id]
        if (left["normalized_input"] != input_row["normalized_text"]
                or right["normalized_input"] != input_row["normalized_text"]):
            raise ValueError(f"engine input differs from production-normalized text: {pair_id}")
        comparisons.append({
            "pair_id": pair_id,
            "source_is_errorful": input_row["is_errorful_source_stratum"],
            "raw_text": input_row["raw_text"],
            "normalization_operation": input_row["normalization_operation"],
            "normalized_input": input_row["normalized_text"],
            "one_pass": compare_plan(left["one_pass"], right["one_pass"]),
            "five_pass": compare_plan(left["five_pass"], right["five_pass"]),
            "production_one_pass": left["one_pass"],
            "canonical_one_pass": right["one_pass"],
            "production_five_pass": left["five_pass"],
            "canonical_five_pass": right["five_pass"],
        })

    fields = (
        "pass_count_equal", "input_text_equal", "tokenization_equal",
        "labels_equal", "pass_outputs_equal", "final_output_equal",
    )
    metrics: dict[str, dict[str, int]] = {}
    for mode in ("one_pass", "five_pass"):
        metrics[mode] = {
            field: sum(bool(row[mode][field]) for row in comparisons)
            for field in fields
        }
    parity = all(
        count == len(comparisons)
        for metric in metrics.values()
        for count in metric.values()
    )
    output = {
        "status": "STAGE3_GEC_PARITY_VALID" if parity else "STAGE3_GEC_PARITY_DIFFERENCES_FOUND",
        "canonical_reference": "Filly reports/mock_defense_colab_eval_20261119/native/app/services/gec.py",
        "production_service": "Filly backend/app/services/gec.py strict stage3_epoch2 profile",
        "checkpoint_path": production["checkpoint_path"],
        "checkpoint_sha256": production["checkpoint_sha256"],
        "run_id": production["loaded_metadata"]["run_id"],
        "model_revision": production["loaded_metadata"]["model_revision"],
        "label_vocab_size": production["loaded_label_count"],
        "label_vocab_sha256": production["loaded_metadata"]["label_vocab_sha256"],
        "production_transformers_version": production["transformers_version"],
        "canonical_transformers_version": canonical["transformers_version"],
        "production_device": production["device"],
        "canonical_device": canonical["device"],
        "source_dataset_path": source["source_dataset_path"],
        "source_dataset_sha256": source["source_dataset_sha256"],
        "source_columns_read": source["source_columns_read"],
        "source_rows_loaded": source["source_rows"],
        "bounded_comparison_rows": len(comparisons),
        "stratum_counts": {
            "errorful": sum(bool(row["source_is_errorful"]) for row in comparisons),
            "identity": sum(not bool(row["source_is_errorful"]) for row in comparisons),
        },
        "test_v2_accessed": False,
        "normalization_is_production_unified": True,
        "exact_normalized_text_handoff_verified": True,
        "metrics": metrics,
        "differences": [
            {"pair_id": row["pair_id"], **{
                mode: row[mode] for mode in ("one_pass", "five_pass")
                if not all(bool(value) for value in row[mode].values())
            }}
            for row in comparisons
            if any(not bool(value) for mode in ("one_pass", "five_pass")
                   for value in row[mode].values())
        ],
        "examples": comparisons,
    }
    SUMMARY.write_text(json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    table = [
        "# Bounded Stage 3 GEC parity review",
        "",
        f"Verdict: `{output['status']}`",
        "",
        f"Compared production `GECService` with the separate canonical Stage 3 bundle service on {len(comparisons)} source-only DEV_v2 rows (five errorful and five identity-source rows). Each engine received exactly the output of the production Candidate D unified normalizer. No target, tag, or TEST_v2 columns were loaded.",
        "",
        f"Checkpoint: `{output['checkpoint_path']}` (SHA-256 `{output['checkpoint_sha256']}`); run `{output['run_id']}`, epoch 2, {output['label_vocab_size']} labels, revision `{output['model_revision']}`.",
        "",
        "| Comparison field | One pass | Five passes |",
        "|---|---:|---:|",
    ]
    for field in fields:
        name = field.replace("_", " ")
        table.append(
            f"| {name} | {metrics['one_pass'][field]}/{len(comparisons)} | "
            f"{metrics['five_pass'][field]}/{len(comparisons)} |"
        )
    table.extend([
        "",
        f"Runtime: production Transformers {production['transformers_version']}; canonical Transformers {canonical['transformers_version']}; both CPU.",
        "",
        "The JSON summary contains every row's normalized input, one-pass and five-pass input/output texts, token sequences, predicted labels, and comparison flags. This bounded DEV_v2 result establishes inference parity only for these ten examples and does not make a model-quality claim.",
        "",
    ])
    REPORT.write_text("\n".join(table), encoding="utf-8")
    print(json.dumps({
        "status": output["status"],
        "rows": len(comparisons),
        "metrics": metrics,
        "differences": len(output["differences"]),
        "summary": str(SUMMARY),
        "report": str(REPORT),
    }, indent=2))


if __name__ == "__main__":
    main()
