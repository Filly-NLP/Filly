"""Reproduce paired current-vs-winner and blocked-mapping diagnostics.

Reads frozen Colab outputs and normalizer candidate strings. Does not run the
normalizer or GEC model.
"""
from __future__ import annotations

import csv
import difflib
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import polars as pl

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
INPUT = HERE.parent / "colab_results_analysis" / "results" / "candidate_gec_outputs.parquet"
FROZEN_CANDIDATES = HERE.parent / "candidate_normalizer_inputs.parquet"
OUTPUT = HERE
EXPECTED_OUTPUT_SHA256 = "1ffbf51096560a36c79609bea65eac04bef8ed0719bd91b3421be438085bd42b"
EXPECTED_FROZEN_CANDIDATES_SHA256 = "99a92c4a1199ed496cda7559c0e5f9adaaf2ac460cd576a9cf17d1bc26b147db"
EXPECTED_ROWS = 8199
CANDIDATES = (
    "candidate_current",
    "candidate_short_lt3_ed1",
    "candidate_short_gate",
    "candidate_short_lt5_ed1",
)
BLOCKED_BY_LENGTH = {2: 263, 3: 1071, 4: 1736}

sys.path.insert(0, str(REPO / "reports" / "normalizer_tuning" / "colab_bundle_src"))
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(HERE.parent))

from filly_gec.evaluation.edit_metrics import final_output_edit_counts  # noqa: E402
from app.services.normalizer import damerau_levenshtein_distance  # noqa: E402
from generate_candidate_inputs import TOKEN_RE  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def align_source_to_text(source: str, text: str) -> tuple[list[str], list[str], dict[int, tuple[int, int]]]:
    """Map source word indices through unchanged spans and single-token replacements.

    A replacement of one source token by one or more output tokens maps to that
    output span. SequenceMatcher is deterministic with autojunk disabled, but
    repeated tokens can still make string-only alignment ambiguous.
    """
    source_tokens = [match.group() for match in TOKEN_RE.finditer(source)]
    output_tokens = [match.group() for match in TOKEN_RE.finditer(text)]
    source_to_output: dict[int, tuple[int, int]] = {}
    opcodes = difflib.SequenceMatcher(
        a=source_tokens, b=output_tokens, autojunk=False
    ).get_opcodes()
    for opcode, i1, i2, j1, j2 in opcodes:
        if opcode == "equal":
            for source_index, output_index in zip(range(i1, i2), range(j1, j2)):
                source_to_output[source_index] = (output_index, output_index + 1)
        elif opcode == "replace" and i2 - i1 == 1 and j2 > j1:
            source_to_output[i1] = (j1, j2)
    return source_tokens, output_tokens, source_to_output


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(records[0]) if records else ["record_status"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        if records:
            writer.writerows(records)
        else:
            writer.writerow({"record_status": "NO_ROWS"})


def new_transform_group() -> dict[str, Any]:
    return {
        "occurrences": 0,
        "sample_ids": set(),
        "noise_type_occurrences": Counter(),
        "normalized_reference_match": 0,
        "normalized_reference_keeps_source": 0,
        "normalized_reference_alignment_missing": 0,
        "rows_with_fp_decrease": set(),
        "rows_with_tp_decrease": set(),
        "rows_with_both_fp_and_tp_decrease": set(),
        "rows_with_fp_increase": set(),
        "rows_with_tp_increase": set(),
        "rows_with_one_aligned_blocked_change": set(),
        "one_aligned_change_fp_decrease": 0,
        "one_aligned_change_fp_increase": 0,
        "one_aligned_change_tp_decrease": 0,
        "one_aligned_change_tp_increase": 0,
    }


def run() -> dict[str, Any]:
    output_hash = sha256_file(INPUT)
    if output_hash != EXPECTED_OUTPUT_SHA256:
        raise ValueError(f"Colab output SHA mismatch: {output_hash}")
    candidate_hash = sha256_file(FROZEN_CANDIDATES)
    if candidate_hash != EXPECTED_FROZEN_CANDIDATES_SHA256:
        raise ValueError(f"Frozen candidate SHA mismatch: {candidate_hash}")

    inference_rows = pl.read_parquet(INPUT).to_dicts()
    frozen_rows = pl.read_parquet(FROZEN_CANDIDATES).to_dicts()
    if len(inference_rows) != EXPECTED_ROWS * len(CANDIDATES):
        raise ValueError("Colab output does not contain 32,796 rows")
    if len(frozen_rows) != EXPECTED_ROWS * len(CANDIDATES):
        raise ValueError("Frozen candidate artifact does not contain 32,796 rows")

    by_candidate: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in inference_rows:
        name, sample_id = row.get("candidate_name"), row.get("sample_id")
        if name not in CANDIDATES or not isinstance(sample_id, str):
            raise ValueError("candidate output has an unexpected candidate or sample id")
        if sample_id in by_candidate[name]:
            raise ValueError(f"duplicate candidate/sample key: {name}/{sample_id}")
        if row.get("evaluation_label") != "PRELIMINARY_SYNTHETIC_TUNING":
            raise ValueError(f"unexpected evaluation label at {name}/{sample_id}")
        if row.get("candidate_gec_error") or not isinstance(row.get("candidate_gec_output"), str):
            raise ValueError(f"missing or failed final GEC output at {name}/{sample_id}")
        by_candidate[name][sample_id] = row
    if set(by_candidate) != set(CANDIDATES) or any(
        len(by_candidate[name]) != EXPECTED_ROWS for name in CANDIDATES
    ):
        raise ValueError("candidate names/support differ from the frozen set")

    frozen_by_key = {
        (row["candidate_name"], row["sample_id"]): row
        for row in frozen_rows
    }
    if len(frozen_by_key) != len(frozen_rows):
        raise ValueError("frozen candidate artifact has duplicate candidate/sample keys")
    if len(frozen_by_key) != len(inference_rows):
        raise ValueError("Colab output and frozen candidate key counts differ")

    current = by_candidate["candidate_current"]
    winner = by_candidate["candidate_short_lt5_ed1"]
    paired: dict[str, dict[str, Any]] = {}
    blocked_by_row: dict[str, list[dict[str, Any]]] = {}
    transformations: dict[tuple[str, str, int, int], dict[str, Any]] = defaultdict(new_transform_group)

    for sample_id, current_row in current.items():
        winner_row = winner[sample_id]
        source = current_row["non_normalized_input"]
        target = current_row["grammar_target"]
        if any(current_row.get(field) != winner_row.get(field) for field in (
            "non_normalized_input", "grammar_target", "primary_noise_type"
        )):
            raise ValueError(f"current/winner common-source mismatch at {sample_id}")

        for candidate_name, output_row in (
            ("candidate_current", current_row),
            ("candidate_short_lt5_ed1", winner_row),
        ):
            frozen = frozen_by_key.get((candidate_name, sample_id))
            if frozen is None or frozen.get("candidate_normalizer_output") != output_row.get("candidate_normalizer_output"):
                raise ValueError(f"normalizer output differs from frozen candidate artifact at {candidate_name}/{sample_id}")
            for field in ("non_normalized_input", "grammar_target", "primary_noise_type"):
                if frozen.get(field) != output_row.get(field):
                    raise ValueError(f"frozen shared field mismatch at {candidate_name}/{sample_id}: {field}")

        current_score = final_output_edit_counts(source, target, current_row["candidate_gec_output"])
        winner_score = final_output_edit_counts(source, target, winner_row["candidate_gec_output"])
        current_exact = current_row["candidate_gec_output"] == target
        winner_exact = winner_row["candidate_gec_output"] == target
        paired[sample_id] = {
            "sample_id": sample_id,
            "primary_noise_type": current_row["primary_noise_type"],
            "current_tp": current_score["tp"],
            "current_fp": current_score["fp"],
            "current_fn": current_score["fn"],
            "winner_tp": winner_score["tp"],
            "winner_fp": winner_score["fp"],
            "winner_fn": winner_score["fn"],
            "current_fp_minus_winner_fp": current_score["fp"] - winner_score["fp"],
            "current_tp_minus_winner_tp": current_score["tp"] - winner_score["tp"],
            "winner_fn_minus_current_fn": winner_score["fn"] - current_score["fn"],
            "current_sentence_exact": current_exact,
            "winner_sentence_exact": winner_exact,
            "winner_exact_improvement": not current_exact and winner_exact,
            "winner_exact_regression": current_exact and not winner_exact,
        }

        source_tokens, current_tokens, current_map = align_source_to_text(
            source, current_row["candidate_normalizer_output"]
        )
        source_tokens_w, winner_tokens, winner_map = align_source_to_text(
            source, winner_row["candidate_normalizer_output"]
        )
        if source_tokens != source_tokens_w:
            raise ValueError(f"source tokenization mismatch at {sample_id}")

        blocked: list[dict[str, Any]] = []
        for source_index, original in enumerate(source_tokens):
            if source_index not in current_map or source_index not in winner_map:
                continue
            cs, ce = current_map[source_index]
            ws, we = winner_map[source_index]
            suggestion = " ".join(current_tokens[cs:ce])
            preserved = " ".join(winner_tokens[ws:we])
            if not original.isalpha() or not 2 <= len(original) < 5:
                continue
            if suggestion.casefold() == original.casefold() or preserved.casefold() != original.casefold():
                continue
            distance = damerau_levenshtein_distance(original.casefold(), suggestion.casefold())
            if distance != 2:
                continue
            blocked.append({
                "sample_id": sample_id,
                "source_index": source_index,
                "primary_noise_type": current_row["primary_noise_type"],
                "source_token": original.casefold(),
                "current_suggestion": suggestion.casefold(),
                "token_length": len(original),
                "edit_distance": distance,
            })
        blocked_by_row[sample_id] = blocked

    # Aggregate each mapping's normalizer-reference and paired sentence outcomes.
    for sample_id, blocked in blocked_by_row.items():
        row = paired[sample_id]
        current_row = current[sample_id]
        source = current_row["non_normalized_input"]
        _, reference_tokens, reference_map = align_source_to_text(source, current_row["normalized_reference"])
        fp_delta = row["current_fp_minus_winner_fp"]
        tp_delta = row["current_tp_minus_winner_tp"]
        for item in blocked:
            key = (
                item["source_token"],
                item["current_suggestion"],
                item["token_length"],
                item["edit_distance"],
            )
            group = transformations[key]
            group["occurrences"] += 1
            group["sample_ids"].add(sample_id)
            group["noise_type_occurrences"][row["primary_noise_type"]] += 1
            source_index = item["source_index"]
            if source_index not in reference_map:
                group["normalized_reference_alignment_missing"] += 1
            else:
                rs, re = reference_map[source_index]
                reference_form = " ".join(reference_tokens[rs:re]).casefold()
                if reference_form == key[1]:
                    group["normalized_reference_match"] += 1
                elif reference_form == key[0]:
                    group["normalized_reference_keeps_source"] += 1
            if fp_delta > 0:
                group["rows_with_fp_decrease"].add(sample_id)
            if tp_delta > 0:
                group["rows_with_tp_decrease"].add(sample_id)
            if fp_delta > 0 and tp_delta > 0:
                group["rows_with_both_fp_and_tp_decrease"].add(sample_id)
            if fp_delta < 0:
                group["rows_with_fp_increase"].add(sample_id)
            if tp_delta < 0:
                group["rows_with_tp_increase"].add(sample_id)
            if len(blocked) == 1:
                group["rows_with_one_aligned_blocked_change"].add(sample_id)
                group["one_aligned_change_fp_decrease"] += max(fp_delta, 0)
                group["one_aligned_change_fp_increase"] += max(-fp_delta, 0)
                group["one_aligned_change_tp_decrease"] += max(tp_delta, 0)
                group["one_aligned_change_tp_increase"] += max(-tp_delta, 0)

    sentence_rows = []
    for sample_id in sorted(paired):
        sentence_rows.append(paired[sample_id] | {
            "aligned_blocked_occurrence_count": len(blocked_by_row[sample_id])
        })

    transform_records = []
    for key, group in transformations.items():
        transform_records.append({
            "source_token": key[0],
            "current_suggestion": key[1],
            "token_length": key[2],
            "edit_distance": key[3],
            "occurrences": group["occurrences"],
            "sentence_support": len(group["sample_ids"]),
            "normalized_reference_match": group["normalized_reference_match"],
            "normalized_reference_keeps_source": group["normalized_reference_keeps_source"],
            "normalized_reference_alignment_missing": group["normalized_reference_alignment_missing"],
            "rows_with_fp_decrease": len(group["rows_with_fp_decrease"]),
            "rows_with_tp_decrease": len(group["rows_with_tp_decrease"]),
            "rows_with_both_fp_and_tp_decrease": len(group["rows_with_both_fp_and_tp_decrease"]),
            "rows_with_fp_increase": len(group["rows_with_fp_increase"]),
            "rows_with_tp_increase": len(group["rows_with_tp_increase"]),
            "rows_with_one_aligned_blocked_change": len(group["rows_with_one_aligned_blocked_change"]),
            "one_aligned_change_net_fp_removed": (
                group["one_aligned_change_fp_decrease"] - group["one_aligned_change_fp_increase"]
            ),
            "one_aligned_change_net_tp_lost": (
                group["one_aligned_change_tp_decrease"] - group["one_aligned_change_tp_increase"]
            ),
            "noise_type_occurrences_json": json.dumps(
                dict(sorted(group["noise_type_occurrences"].items())),
                ensure_ascii=False,
                sort_keys=True,
            ),
        })
    transform_records.sort(key=lambda row: (
        -row["occurrences"], row["source_token"], row["current_suggestion"]
    ))

    current_totals = {
        "support": len(current),
        "TP": sum(row["current_tp"] for row in paired.values()),
        "FP": sum(row["current_fp"] for row in paired.values()),
        "FN": sum(row["current_fn"] for row in paired.values()),
        "sentence_exact_count": sum(row["current_sentence_exact"] for row in paired.values()),
    }
    winner_totals = {
        "support": len(winner),
        "TP": sum(row["winner_tp"] for row in paired.values()),
        "FP": sum(row["winner_fp"] for row in paired.values()),
        "FN": sum(row["winner_fn"] for row in paired.values()),
        "sentence_exact_count": sum(row["winner_sentence_exact"] for row in paired.values()),
    }
    fp_deltas = [row["current_fp_minus_winner_fp"] for row in paired.values()]
    tp_deltas = [row["current_tp_minus_winner_tp"] for row in paired.values()]

    write_csv(OUTPUT / "blocked_transformation_comparison.csv", transform_records)
    write_csv(OUTPUT / "current_winner_sentence_deltas.csv", sentence_rows)

    summary: dict[str, Any] = {
        "status": "BLOCKED_TRANSFORMATION_ANALYSIS_REPRODUCED",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "normalizer_invoked": False,
        "colab_output_path": str(INPUT),
        "colab_output_sha256": output_hash,
        "frozen_candidate_path": str(FROZEN_CANDIDATES),
        "frozen_candidate_sha256": candidate_hash,
        "candidate_names": list(CANDIDATES),
        "rows_per_candidate": EXPECTED_ROWS,
        "common_source_fields": ["non_normalized_input", "grammar_target"],
        "final_prediction_field": "candidate_gec_output",
        "candidate_current": current_totals,
        "candidate_short_lt5_ed1": winner_totals,
        "current_minus_winner_net_fp_removed": sum(fp_deltas),
        "current_minus_winner_net_tp_lost": sum(tp_deltas),
        "winner_minus_current_net_fn_added": winner_totals["FN"] - current_totals["FN"],
        "winner_exact_improvement_rows": sum(row["winner_exact_improvement"] for row in paired.values()),
        "winner_exact_regression_rows": sum(row["winner_exact_regression"] for row in paired.values()),
        "rows_with_fp_decrease": sum(delta > 0 for delta in fp_deltas),
        "rows_with_fp_increase": sum(delta < 0 for delta in fp_deltas),
        "rows_with_tp_decrease": sum(delta > 0 for delta in tp_deltas),
        "rows_with_tp_increase": sum(delta < 0 for delta in tp_deltas),
        "generation_summary_blocked_attempts_by_length": {str(k): v for k, v in BLOCKED_BY_LENGTH.items()},
        "generation_summary_blocked_attempts_total": sum(BLOCKED_BY_LENGTH.values()),
        "this_script_aligned_occurrences": sum(len(values) for values in blocked_by_row.values()),
        "this_script_aligned_rows": sum(bool(values) for values in blocked_by_row.values()),
        "unmapped_generation_attempts_under_this_script_alignment": (
            sum(BLOCKED_BY_LENGTH.values()) - sum(len(values) for values in blocked_by_row.values())
        ),
        "this_script_unique_aligned_transformations": len(transform_records),
        "alignment_method": (
            "Separate deterministic SequenceMatcher alignments from source to current and winner candidate strings "
            "using generate_candidate_inputs.TOKEN_RE with autojunk=False. Accept equal token blocks and a replacement "
            "of one source token by one or more output tokens. Retain source token length 2-4 when current changes it, "
            "winner preserves it, and unrestricted DLD is exactly 2."
        ),
        "alignment_limit": (
            "Repeated tokens and phrase changes can make string alignment sensitive to the selected SequenceMatcher "
            "alignment. The frozen generation diagnostic is the authoritative total (3,070 blocked attempts); "
            "the transformation table is the subset aligned by this script. Sentence FP/TP associations are not "
            "token-causal assignments."
        ),
        "outputs": {},
    }
    for name in ("blocked_transformation_comparison.csv", "current_winner_sentence_deltas.csv"):
        path = OUTPUT / name
        summary["outputs"][name] = {
            "sha256": sha256_file(path),
            "rows": len(transform_records) if name.startswith("blocked_") else len(sentence_rows),
        }
    summary_path = OUTPUT / "blocked_transformation_diagnostics.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["outputs"][summary_path.name] = {
        "sha256": sha256_file(summary_path),
        "rows": None,
    }
    return summary


if __name__ == "__main__":
    result = run()
    print(json.dumps({
        key: result[key] for key in (
            "status",
            "colab_output_sha256",
            "frozen_candidate_sha256",
            "candidate_current",
            "candidate_short_lt5_ed1",
            "current_minus_winner_net_fp_removed",
            "current_minus_winner_net_tp_lost",
            "this_script_aligned_occurrences",
            "this_script_aligned_rows",
            "this_script_unique_aligned_transformations",
            "outputs",
        )
    }, indent=2))
