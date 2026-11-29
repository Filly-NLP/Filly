"""Compare exact one-pass production and canonical GEC traces for 100 rows."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT = HERE / "stage3_dev_gec_parity_100_inputs.json"
PROD = HERE / "stage3_dev_production_gec_100.json"
CANON = HERE / "stage3_dev_canonical_gec_100.json"
SUMMARY = HERE / "stage3_dev_gec_parity_100_summary.json"
REPORT = HERE / "STAGE3_PRODUCTION_PARITY_100_REPORT.md"

FIELDS = (
    "pass_count_equal",
    "input_text_equal",
    "tokenization_equal",
    "labels_equal",
    "pass_outputs_equal",
    "final_output_equal",
)


def main() -> None:
    source = json.loads(INPUT.read_text(encoding="utf-8"))
    production = json.loads(PROD.read_text(encoding="utf-8"))
    canonical = json.loads(CANON.read_text(encoding="utf-8"))
    for name, result in (("production", production), ("canonical", canonical)):
        if result.get("status") != "REAL_STAGE3_GEC_PARITY_100_ENGINE_COMPLETE":
            raise ValueError(f"{name} result has an invalid status")
        if result.get("engine") != name or result.get("test_v2_accessed") is not False:
            raise ValueError(f"{name} result has an invalid engine or TEST_v2 receipt")
        if result.get("checkpoint_sha256") != "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449":
            raise ValueError(f"{name} checkpoint identity mismatch")
        if result.get("loaded_metadata", {}).get("model_revision") != "acb6b204dfb1afdd7476eae5da234cbcf8899846":
            raise ValueError(f"{name} model revision mismatch")
        if result.get("loaded_label_count") != 1916:
            raise ValueError(f"{name} label count mismatch")
        if result.get("source_dataset_sha256") != source.get("source_dataset_sha256"):
            raise ValueError(f"{name} source dataset mismatch")
    rows = source.get("examples")
    if source.get("status") != "SOURCE_ONLY_STAGE3_DEV_PARITY_100_PREPARED" or len(rows) != 100:
        raise ValueError("sample manifest is invalid")
    prod_by_id = {row["pair_id"]: row for row in production["examples"]}
    canon_by_id = {row["pair_id"]: row for row in canonical["examples"]}
    expected_ids = {row["pair_id"] for row in rows}
    if len(prod_by_id) != 100 or set(prod_by_id) != expected_ids or set(canon_by_id) != expected_ids:
        raise ValueError("engine outputs do not cover the exact 100-row sample")

    comparisons = []
    counts = Counter()
    changed_rows = 0
    lengths = []
    for sample in rows:
        pair_id = sample["pair_id"]
        left, right = prod_by_id[pair_id], canon_by_id[pair_id]
        if left["input_text"] != sample["raw_text"] or right["input_text"] != sample["raw_text"]:
            raise ValueError(f"input mismatch for {pair_id}")
        lp, rp = left["passes"], right["passes"]
        pass_count_equal = len(lp) == len(rp) == 1
        if not pass_count_equal:
            tokenization_equal = labels_equal = pass_outputs_equal = input_text_equal = False
        else:
            input_text_equal = lp[0]["input_text"] == rp[0]["input_text"] == sample["raw_text"]
            tokenization_equal = (
                lp[0]["input_tokens"] == rp[0]["input_tokens"]
                and lp[0]["output_tokens"] == rp[0]["output_tokens"]
            )
            labels_equal = lp[0]["labels"] == rp[0]["labels"]
            pass_outputs_equal = lp[0]["output_text"] == rp[0]["output_text"]
        final_output_equal = left["corrected_text"] == right["corrected_text"]
        fields = {
            "pass_count_equal": pass_count_equal,
            "input_text_equal": input_text_equal,
            "tokenization_equal": tokenization_equal,
            "labels_equal": labels_equal,
            "pass_outputs_equal": pass_outputs_equal,
            "final_output_equal": final_output_equal,
        }
        for key, value in fields.items():
            counts[key] += int(value)
        changed_rows += int(left["corrected_text"] != left["input_text"])
        lengths.append(len(sample["raw_text"]))
        comparisons.append({
            "pair_id": pair_id,
            "source_is_errorful": sample["source_is_errorful"],
            "input_chars": len(sample["raw_text"]),
            **fields,
            "production_output": left["corrected_text"],
            "canonical_output": right["corrected_text"],
        })

    parity = all(counts[field] == 100 for field in FIELDS)
    output = {
        "status": "STAGE3_PRODUCTION_PARITY_100_VALID" if parity else "STAGE3_PRODUCTION_PARITY_100_DIFFERENCES_FOUND",
        "sample_rows": 100,
        "stratum_counts": {"errorful_source": 50, "identity_source": 50},
        "source_columns_read": source["source_columns_read"],
        "source_dataset_sha256": source["source_dataset_sha256"],
        "test_v2_accessed": False,
        "normalizer_applied": False,
        "iteration_policy": "fixed one pass per nonempty input; no convergence stop",
        "production_transformers_version": production["transformers_version"],
        "canonical_transformers_version": canonical["transformers_version"],
        "production_torch_version": production["torch_version"],
        "canonical_torch_version": canonical["torch_version"],
        "checkpoint_path": production["checkpoint_path"],
        "checkpoint_sha256": production["checkpoint_sha256"],
        "run_id": production["loaded_metadata"]["run_id"],
        "epoch": 2,
        "label_count": 1916,
        "label_vocab_sha256": production["loaded_metadata"]["label_vocab_sha256"],
        "model_revision": production["loaded_metadata"]["model_revision"],
        "fields_equal": {field: counts[field] for field in FIELDS},
        "production_changed_rows": changed_rows,
        "input_char_length_min": min(lengths),
        "input_char_length_max": max(lengths),
        "input_char_length_mean": round(sum(lengths) / len(lengths), 2),
        "differences": [row for row in comparisons if not all(row[field] for field in FIELDS)],
        "examples": comparisons,
    }
    SUMMARY.write_text(json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    report = [
        "# Stage 3 production parity on 100 DEV_v2 inputs",
        "",
        f"Verdict: `{output['status']}`",
        "",
        "Production `GECService` and the separate canonical Stage 3 wrapper each ran the same 100 source-only DEV_v2 inputs through exactly one pass. The cohort contains 50 rows in each `is_errorful` source stratum, selected deterministically by SHA-256 ranking of `pair_id`; only `pair_id`, `source_text`, and `is_errorful` were read from the dataset. The model received raw source text directly; normalization was not part of this GEC-only parity run.",
        "",
        f"Source DEV_v2 SHA-256: `{output['source_dataset_sha256']}`. TEST_v2 accessed: `{output['test_v2_accessed']}`.",
        f"Checkpoint: `{output['checkpoint_path']}`; SHA-256 `{output['checkpoint_sha256']}`; run `{output['run_id']}`, epoch 2, {output['label_count']} labels; label vocabulary SHA-256 `{output['label_vocab_sha256']}`; encoder revision `{output['model_revision']}`.",
        f"Runtime: Transformers {output['production_transformers_version']} in production and {output['canonical_transformers_version']} in canonical; both ran on CPU.",
        "",
        "| Comparison | Exact agreements |",
        "|---|---:|",
    ]
    labels = {
        "pass_count_equal": "Exactly one pass",
        "input_text_equal": "Per-pass input text",
        "tokenization_equal": "Input and output tokenization",
        "labels_equal": "Predicted tag sequence",
        "pass_outputs_equal": "Pass output text",
        "final_output_equal": "Final output text",
    }
    report.extend(f"| {labels[field]} | {counts[field]}/100 |" for field in FIELDS)
    report.extend([
        "",
        f"The production engine changed {changed_rows}/100 inputs. Character lengths ranged from {min(lengths)} to {max(lengths)} (mean {output['input_char_length_mean']}). Row-level comparisons are in `{SUMMARY.name}`; the two engine receipts preserve token and label traces.",
        "",
        "This validates implementation parity for this deterministic DEV_v2 sample only. It does not evaluate correction quality or cover normalized end-to-end behavior; the sample is source-stratified and capped at 300 characters.",
        "",
    ])
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": output["status"], "rows": 100, "fields_equal": output["fields_equal"],
                      "differences": len(output["differences"]), "summary": str(SUMMARY), "report": str(REPORT)}, indent=2))


if __name__ == "__main__":
    main()
