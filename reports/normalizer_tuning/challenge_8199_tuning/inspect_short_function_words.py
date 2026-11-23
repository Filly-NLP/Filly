"""Inspect a fixed inventory of short Filipino function forms on frozen inputs.

This report reads the already frozen candidate Parquet and never rewrites it or
its manifest. It uses the production normalizer only to explain attempts,
curated bypasses, accepts, and gate abstentions for the named short-word set.
"""

from __future__ import annotations

import csv
import difflib
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

import generate_candidate_inputs as generation


HERE = Path(__file__).resolve().parent
CANDIDATE_PARQUET = HERE / "candidate_normalizer_inputs.parquet"
EXPECTED_CANDIDATE_SHA256 = "99a92c4a1199ed496cda7559c0e5f9adaaf2ac460cd576a9cf17d1bc26b147db"
SHORT_FUNCTION_WORDS = frozenset(
    "ako ang at ay ba di ka ko mo na ng ni pa po sa si to mga ito iyan iyon siya sila "
    "kami tayo kayo kita daw raw din rin nga man lang sana kung may oo yung"
    .split()
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def eligible_word_spans(text: str, normalizer: Any) -> list[tuple[str, int, int, bool]]:
    protected_spans = generation.normalizer_module_protected_spans(text)
    curated_spans: list[tuple[int, int, bool]] = []
    if normalizer.use_curated_mappings and normalizer._curated_pattern is not None:
        for match in normalizer._curated_pattern.finditer(text):
            start, end = match.span()
            if generation._overlaps(start, end, protected_spans):
                continue
            key = " ".join(match.group().strip().split()).casefold()
            mapping = normalizer.curated_mappings.get(key)
            if mapping is not None:
                suggestion = normalizer_module_apply_case(match.group(), str(mapping["normalized"]))
                curated_spans.append((start, end, suggestion != match.group()))

    result: list[tuple[str, int, int, bool]] = []
    index = 0
    while index < len(text):
        if not text[index].isalpha():
            index += 1
            continue
        start = index
        index += 1
        while index < len(text) and generation.normalizer_module_is_word_letter(text[index]):
            index += 1
        end = index
        if (start > 0 and (text[start - 1].isdigit() or text[start - 1] == "_")) or (
            end < len(text) and (text[end].isdigit() or text[end] == "_")
        ):
            continue
        if generation._overlaps(start, end, protected_spans):
            continue
        curated_change = any(
            curated_start <= start and end <= curated_end and changed
            for curated_start, curated_end, changed in curated_spans
        )
        result.append((text[start:end], start, end, curated_change))
    return result


def normalizer_module_apply_case(source: str, suggestion: str) -> str:
    from app.services.normalizer import _apply_case

    return _apply_case(source, suggestion)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_report() -> dict[str, Any]:
    parquet_sha = sha256_file(CANDIDATE_PARQUET)
    if parquet_sha != EXPECTED_CANDIDATE_SHA256:
        raise ValueError(f"Frozen candidate Parquet SHA mismatch: {parquet_sha}")

    frame = pl.read_parquet(CANDIDATE_PARQUET)
    source_rows = (
        frame.filter(pl.col("candidate_name") == "candidate_current")
        .select("sample_id", "primary_noise_type", "non_normalized_input")
        .to_dicts()
    )
    if len(source_rows) != 8199 or len({row["sample_id"] for row in source_rows}) != 8199:
        raise ValueError("Frozen current-candidate block must contain 8,199 unique rows")

    normalizers = generation.make_normalizers(generation.REPO)
    output_by_candidate = {
        candidate: {
            row["sample_id"]: row["candidate_normalizer_output"] or ""
            for row in frame.filter(pl.col("candidate_name") == candidate)
            .select("sample_id", "candidate_normalizer_output")
            .to_dicts()
        }
        for candidate, _config in generation.CANDIDATES
    }
    rows: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    stats: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    output_cache: dict[tuple[str, str], tuple[str, int | None]] = {}
    source_occurrences: Counter[str] = Counter()

    for row in source_rows:
        text = row["non_normalized_input"] or ""
        word_spans = eligible_word_spans(text, normalizers["candidate_current"])
        for token, _start, _end, _curated_change in word_spans:
            lowered = token.casefold()
            if lowered in SHORT_FUNCTION_WORDS:
                source_occurrences[lowered] += 1

        for candidate, _config in generation.CANDIDATES:
            normalizer = normalizers[candidate]
            current_normalizer = normalizers["candidate_current"]
            output_counts = Counter(
                token.casefold()
                for token in generation.token_values(output_by_candidate[candidate][row["sample_id"]])
                if token.casefold() in SHORT_FUNCTION_WORDS
            )
            source_counts = Counter(
                token.casefold() for token, _start, _end, _curated in word_spans
                if token.casefold() in SHORT_FUNCTION_WORDS
            )
            for word in SHORT_FUNCTION_WORDS:
                stats[(candidate, word)]["candidate_output_occurrences"] += output_counts[word]
                stats[(candidate, word)]["net_output_occurrence_delta"] += output_counts[word] - source_counts[word]
            for token, start, end, curated_change in word_spans:
                lowered = token.casefold()
                if lowered not in SHORT_FUNCTION_WORDS:
                    continue
                key = (candidate, lowered)
                stats[key]["source_occurrences"] += 1
                if curated_change:
                    stats[key]["curated_mapping_tokens"] += 1
                    if len(examples) < 500:
                        examples.append(
                            {
                                "candidate_name": candidate,
                                "sample_id": row["sample_id"],
                                "primary_noise_type": row["primary_noise_type"],
                                "source_token": token,
                                "candidate_output": "curated mapping applied to containing form",
                                "status": "curated_mapping_bypass",
                                "source_context": text,
                            }
                        )
                    continue

                if not (2 <= len(lowered) <= 128) or lowered in normalizer.vocabulary:
                    continue
                stats[key]["normalization_attempts"] += 1
                for selected_normalizer in (current_normalizer, normalizer):
                    cache_key = (candidate, lowered) if selected_normalizer is normalizer else ("candidate_current", lowered)
                    if cache_key not in output_cache:
                        output_cache[cache_key] = selected_normalizer._normalize_automatic(token)
                current_output, distance = output_cache[("candidate_current", lowered)]
                candidate_output, _candidate_distance = output_cache[(candidate, lowered)]
                changed_by_current = current_output.casefold() != lowered
                changed_by_candidate = candidate_output.casefold() != lowered
                if changed_by_candidate:
                    stats[key]["accepted_automatic_normalizations"] += 1
                if changed_by_current and not changed_by_candidate:
                    stats[key]["blocked_automatic_normalizations"] += 1
                    if len(examples) < 500:
                        examples.append(
                            {
                                "candidate_name": candidate,
                                "sample_id": row["sample_id"],
                                "primary_noise_type": row["primary_noise_type"],
                                "source_token": token,
                                "candidate_output": token,
                                "status": f"blocked_dld{distance}_short_token_gate",
                                "source_context": text,
                            }
                        )

    output_example_counts: Counter[tuple[str, str]] = Counter()
    for candidate, _config in generation.CANDIDATES:
        candidate_rows = frame.filter(pl.col("candidate_name") == candidate).select(
            "sample_id", "non_normalized_input", "candidate_normalizer_output", "primary_noise_type"
        ).to_dicts()
        for row in candidate_rows:
            source_tokens = [token.casefold() for token in generation.token_values(row["non_normalized_input"] or "")]
            output_tokens = [token.casefold() for token in generation.token_values(row["candidate_normalizer_output"] or "")]
            matcher = difflib.SequenceMatcher(a=source_tokens, b=output_tokens, autojunk=False)
            for operation, source_start, source_end, output_start, output_end in matcher.get_opcodes():
                if operation not in ("replace", "insert"):
                    continue
                source_span = source_tokens[source_start:source_end]
                output_span = output_tokens[output_start:output_end]
                for output_word in output_span:
                    if output_word not in SHORT_FUNCTION_WORDS or output_word in source_span:
                        continue
                    example_key = (candidate, output_word)
                    output_example_counts[example_key] += 1
                    if output_example_counts[example_key] <= 10:
                        examples.append(
                            {
                                "candidate_name": candidate,
                                "sample_id": row["sample_id"],
                                "primary_noise_type": row["primary_noise_type"],
                                "source_token": " ".join(source_span),
                                "candidate_output": " ".join(output_span),
                                "function_word": output_word,
                                "alignment_operation": operation,
                                "status": "normalizer_emitted_common_function_form",
                                "source_context": row["non_normalized_input"],
                            }
                        )

    for candidate, _config in generation.CANDIDATES:
        for word in sorted(SHORT_FUNCTION_WORDS, key=lambda value: (len(value), value)):
            values = stats[(candidate, word)]
            rows.append(
                {
                    "candidate_name": candidate,
                    "function_word": word,
                    "token_length": len(word),
                    "source_occurrences": values["source_occurrences"],
                    "candidate_output_occurrences": values["candidate_output_occurrences"],
                    "net_output_occurrence_delta": values["net_output_occurrence_delta"],
                    "newly_emitted_output_forms": output_example_counts[(candidate, word)],
                    "normalization_attempts": values["normalization_attempts"],
                    "accepted_automatic_normalizations": values["accepted_automatic_normalizations"],
                    "blocked_automatic_normalizations": values["blocked_automatic_normalizations"],
                    "abstentions_introduced": values["blocked_automatic_normalizations"],
                    "curated_mapping_tokens": values["curated_mapping_tokens"],
                }
            )

    counts_path = HERE / "candidate_short_function_word_diagnostics.csv"
    examples_path = HERE / "candidate_short_function_word_examples.csv"
    summary_path = HERE / "candidate_short_function_word_diagnostics.md"
    write_csv(
        counts_path,
        rows,
        [
            "candidate_name", "function_word", "token_length", "source_occurrences",
            "candidate_output_occurrences", "net_output_occurrence_delta",
            "newly_emitted_output_forms",
            "normalization_attempts", "accepted_automatic_normalizations",
            "blocked_automatic_normalizations", "abstentions_introduced", "curated_mapping_tokens",
        ],
    )
    write_csv(
        examples_path,
        examples,
        ["candidate_name", "sample_id", "primary_noise_type", "source_token", "candidate_output", "function_word", "alignment_operation", "status", "source_context"],
    )

    summary = [
        "# Short Filipino function-word diagnosis",
        "",
        "This is a separate local diagnostic over the frozen candidate inputs. It does not modify the candidate Parquet or its manifest.",
        "The inspected inventory is an explicit set of common short Filipino forms, not a complete linguistic lexicon.",
        f"Frozen candidate Parquet SHA-256: `{parquet_sha}`.",
        f"Source occurrences across the 8,199 raw inputs: {sum(source_occurrences.values()):,} tokens across {len(source_occurrences)} inventory forms.",
        "",
        "| Candidate | Source occurrences | Output occurrence delta | Automatic attempts on listed source forms | Accepted auto changes to listed source forms | Blocked listed source forms / abstentions | Curated mapping tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for candidate, _config in generation.CANDIDATES:
        subset = [row for row in rows if row["candidate_name"] == candidate]
        summary.append(
            f"| `{candidate}` | {sum(row['source_occurrences'] for row in subset):,} | {sum(row['net_output_occurrence_delta'] for row in subset):+d} | {sum(row['normalization_attempts'] for row in subset):,} | {sum(row['accepted_automatic_normalizations'] for row in subset):,} | {sum(row['blocked_automatic_normalizations'] for row in subset):,} | {sum(row['curated_mapping_tokens'] for row in subset):,} |"
        )
    summary.extend(
        [
            "",
            "Source occurrences count exact matches to the listed forms in the raw input. Automatic attempts follow the production normalizer's token eligibility and vocabulary checks. Curated forms bypass automatic DLD gating.",
            "Output occurrence delta is a net token-frequency change, not a one-to-one correction count. The examples file shows source-relative aligned spans where a candidate emitted a listed function form from a different token span.",
            f"Source-relative transformation examples are in `{examples_path.name}` ({len(examples)} rows; capped at 10 per candidate and output form).",
            "",
            "## Token-level counts",
            "",
            "| Word | Length | Raw source occurrences | Current accepted source form | Short<3 accepted source form | Short<3 blocked | Short<4 accepted source form | Short<4 blocked | Short<5 accepted source form | Short<5 blocked | Current emitted from other span | Short<3 emitted from other span | Short<4 emitted from other span | Short<5 emitted from other span |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for word in sorted(SHORT_FUNCTION_WORDS, key=lambda value: (len(value), value)):
        detailed_counts = [
            stats[("candidate_current", word)]["accepted_automatic_normalizations"],
            stats[("candidate_short_lt3_ed1", word)]["accepted_automatic_normalizations"],
            stats[("candidate_short_lt3_ed1", word)]["blocked_automatic_normalizations"],
            stats[("candidate_short_gate", word)]["accepted_automatic_normalizations"],
            stats[("candidate_short_gate", word)]["blocked_automatic_normalizations"],
            stats[("candidate_short_lt5_ed1", word)]["accepted_automatic_normalizations"],
            stats[("candidate_short_lt5_ed1", word)]["blocked_automatic_normalizations"],
            output_example_counts[("candidate_current", word)],
            output_example_counts[("candidate_short_lt3_ed1", word)],
            output_example_counts[("candidate_short_gate", word)],
            output_example_counts[("candidate_short_lt5_ed1", word)],
        ]
        summary.append(
            f"| `{word}` | {len(word)} | {source_occurrences[word]} | "
            + " | ".join(str(value) for value in detailed_counts)
            + " |"
        )
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")

    report = {
        "status": "SHORT_FUNCTION_WORD_DIAGNOSIS_COMPLETE",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING_DIAGNOSTIC",
        "frozen_candidate_parquet_sha256": parquet_sha,
        "diagnostic_script_sha256": sha256_file(Path(__file__).resolve()),
        "function_word_inventory": sorted(SHORT_FUNCTION_WORDS),
        "source_occurrences": sum(source_occurrences.values()),
        "rows": len(source_rows),
        "outputs": {
            counts_path.name: {"sha256": sha256_file(counts_path), "rows": len(rows)},
            examples_path.name: {"sha256": sha256_file(examples_path), "rows": len(examples)},
            summary_path.name: {"sha256": sha256_file(summary_path), "rows": None},
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    report_path = HERE / "candidate_short_function_word_diagnostics.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(build_report(), indent=2, ensure_ascii=False))
