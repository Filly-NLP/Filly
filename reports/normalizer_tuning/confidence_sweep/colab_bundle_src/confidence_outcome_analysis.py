"""Summarize sentence-level outcomes co-occurring with token confidence features."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from filly_gec.evaluation.edit_metrics import _final_output_edit_sets, final_output_edit_counts

LABEL = "PRELIMINARY_SYNTHETIC_TUNING"
CAUTION = "Sentence-level association only; no token-level causal claim is supported."


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def margin_bucket(event: dict) -> str:
    candidate_count = int(event.get("candidate_count") or 0)
    if candidate_count == 0:
        return "no_candidate"
    if candidate_count == 1:
        return "single_candidate"
    margin = event.get("dld_margin")
    if margin in (None, ""):
        return "no_runner_up"
    value = int(margin)
    return "0" if value == 0 else "1" if value == 1 else "2" if value == 2 else "3+"


def analyze(events: list[dict], predictions: dict[tuple[str, str], dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str, str, str, str], Counter] = {}
    for event in events:
        candidate = str(event.get("candidate_name", ""))
        sample_id = str(event.get("sample_id", ""))
        prediction_row = predictions.get((candidate, sample_id))
        if prediction_row is None:
            raise ValueError(f"No candidate prediction for diagnostic event {candidate}/{sample_id}")
        source = prediction_row["non_normalized_input"]
        target = prediction_row["grammar_target"]
        prediction = prediction_row["candidate_gec_output"]
        counts = final_output_edit_counts(source, target, prediction)
        e_before = int(counts["gold_edit_count"])
        e_after = int(sum(_final_output_edit_sets(prediction, target).values()))
        outcome = "improved" if e_after < e_before else "deteriorated" if e_after > e_before else "unchanged"
        candidate_count = int(event.get("candidate_count") or 0)
        availability = "none" if candidate_count == 0 else "single" if candidate_count == 1 else "multiple"
        eligible = event.get("eligible")
        default_action = "normalize" if eligible is True or str(eligible).lower() == "true" else "keep"
        action = str(event.get("action") or default_action)
        reason = str(event.get("decision_reason") or "unspecified")
        key = (
            candidate,
            str(event.get("primary_noise_type", prediction_row["primary_noise_type"])),
            margin_bucket(event),
            action,
            reason,
            availability,
        )
        bucket = grouped.setdefault(key, Counter())
        bucket["diagnostic_token_attempts_cooccurring_with_sentence_outcome"] += 1
        bucket[outcome] += 1
        bucket["accepted_automatic_corrections"] += int(eligible is True or str(eligible).lower() == "true")
        gate_permits = event.get("short_lt5_ed1_permits")
        bucket["short_lt5_ed1_permits"] += int(gate_permits is True or str(gate_permits).lower() == "true")
    return [
        {
            "evaluation_label": LABEL,
            "candidate_name": key[0],
            "primary_noise_type": key[1],
            "dld_margin_bucket": key[2],
            "selected_action": key[3],
            "decision_reason": key[4],
            "candidate_availability": key[5],
            **dict(values),
            "interpretation": CAUTION,
        }
        for key, values in sorted(grouped.items())
    ]


def run(args) -> list[dict]:
    diag_path = Path(args.diagnostics)
    outputs_path = Path(args.candidate_outputs)
    output_manifest_path = Path(args.inference_manifest)
    candidate_manifest_path = Path(args.candidate_manifest)
    manifest = json.loads(output_manifest_path.read_text(encoding="utf-8"))
    candidate_manifest = json.loads(candidate_manifest_path.read_text(encoding="utf-8"))
    if sha256(outputs_path) != manifest.get("output_sha256"):
        raise ValueError("candidate output artifact SHA does not match inference manifest")
    if sha256(diag_path) != candidate_manifest.get("output_files", {}).get(diag_path.name, {}).get("sha256"):
        raise ValueError("confidence diagnostic events SHA does not match frozen candidate manifest")
    if (manifest.get("checkpoint_sha256") != "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
            or manifest.get("evaluation_label") != LABEL
            or candidate_manifest.get("candidate_output_sha256") != manifest.get("candidate_artifact_sha256")):
        raise ValueError("candidate outcome artifacts have mismatched tuning or checkpoint provenance")
    rows = pq.read_table(outputs_path).to_pylist()
    predictions = {}
    for row in rows:
        identity = (str(row["candidate_name"]), str(row["sample_id"]))
        if identity in predictions or row.get("candidate_gec_error") or not isinstance(row.get("candidate_gec_output"), str):
            raise ValueError(f"candidate prediction is duplicate or invalid at {identity}")
        predictions[identity] = row
    with diag_path.open("r", encoding="utf-8-sig", newline="") as stream:
        events = list(csv.DictReader(stream))
    records = analyze(events, predictions)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = output_dir / "confidence_sentence_outcome_associations.csv"
    fields = list(dict.fromkeys(key for row in records for key in row))
    with out_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    summary = {
        "status": "CONFIDENCE_OUTCOME_ASSOCIATIONS_COMPLETE",
        "evaluation_label": LABEL,
        "interpretation": CAUTION,
        "diagnostic_rows": len(events),
        "candidate_output_rows": len(rows),
        "candidate_output_sha256": sha256(outputs_path),
        "diagnostic_events_sha256": sha256(diag_path),
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "association_rows": len(records),
        "output_path": str(out_csv),
        "test_v2_accessed": False,
    }
    (output_dir / "confidence_sentence_outcome_associations.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", required=True)
    parser.add_argument("--candidate-outputs", required=True)
    parser.add_argument("--candidate-manifest", required=True)
    parser.add_argument("--inference-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
