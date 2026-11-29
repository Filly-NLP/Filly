"""Deterministic SME-focus selector and diagnostics for FILLY GEC raw outputs.

This script consumes an existing predictions CSV. It never loads a model or
opens the frozen GEG dataset. Missing predictions produce an explicit blocked
report and a header-only failures CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "reports" / "gec_all_tags_predictions.csv"
DEFAULT_REPORT = ROOT / "reports" / "GEC_SME_FOCUS_DIAGNOSTICS.md"
DEFAULT_FAILURES = ROOT / "reports" / "GEC_SME_FOCUS_FAILURES.csv"
TAXONOMY = ROOT.parent / "Grammar-Error-Generator" / "resources" / "balarila_tags.yaml"
TEST_ARTIFACT = (
    "Grammar-Error-Generator/data/phase10-final-1m-r3-20260928/"
    "synthetic_test/final.parquet"
)

PRONOUN_TAGS = {"$REPLACE_nila", "$REPLACE_niya", "$REPLACE_sila", "$REPLACE_siya"}
CASE_TAGS = {"$TRANSFORM_CASE_CAPITAL", "$TRANSFORM_CASE_LOWER"}
MISSING_TAGS = {"$APPEND_t1"}
MORPH_TAGS = {
    "$TRANSFORM_VERB_BASE", "$TRANSFORM_VERB_COMPACT", "$TRANSFORM_VERB_COMPOBJ",
    "$TRANSFORM_VERB_CONTACT", "$TRANSFORM_VERB_CONTOBJ", "$TRANSFORM_VERB_INCACT",
    "$TRANSFORM_VERB_INCOBJ", "$TRANSFORM_VERB_RECCOMP",
}
PRONOUN_PAIRS = {
    ("sila", "nila"), ("siya", "niya"), ("nila", "sila"), ("niya", "siya"),
}
TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?|[^\w\s]", re.UNICODE)
REPEAT_PUNCT_RE = re.compile(r"([!?.,;:])\1+")

FAILURE_FIELDS = [
    "pair_id", "focus_group", "generation_tag", "expected_gec_tag", "source", "target",
    "pass_1", "pass_2", "pass_3", "pass_4", "pass_5", "final_output",
    "failure_reason", "derived_detail",
]


def truthy(value: Any) -> bool:
    return str(value).strip().casefold() in {"1", "true", "yes", "y"}


def token_list(text: str) -> list[str]:
    return TOKEN_RE.findall(text or "")


def pronoun_direction(source: str, target: str) -> str | None:
    src, tgt = token_list(source), token_list(target)
    matches = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, src, tgt, autojunk=False).get_opcodes():
        if tag == "replace" and i2 - i1 == 1 and j2 - j1 == 1:
            pair = (src[i1].casefold(), tgt[j1].casefold())
            if pair in PRONOUN_PAIRS:
                matches.append(f"{pair[0]} -> {pair[1]}")
    return matches[0] if len(matches) == 1 else None


def capitalization_detail(source: str, target: str) -> str:
    src, tgt = token_list(source), token_list(target)
    details = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, src, tgt, autojunk=False).get_opcodes():
        if op != "replace" or i2 - i1 != 1 or j2 - j1 != 1:
            continue
        old, new = src[i1], tgt[j1]
        if not (old.isalpha() and new.isalpha() and old.casefold() == new.casefold() and old != new):
            continue
        initial = i1 == 0 or (i1 > 0 and src[i1 - 1] in {".", "?", "!"})
        adjacent_punctuation = (i1 > 0 and not src[i1 - 1].isalnum()) or (
            i1 + 1 < len(src) and not src[i1 + 1].isalnum()
        )
        details.append(
            f"{old}->{new}; {'sentence-initial' if initial else 'non-initial'}; "
            f"{'punctuation-adjacent' if adjacent_punctuation else 'not punctuation-adjacent'}"
        )
    return "; ".join(details)


def missing_word_detail(source: str, target: str) -> str:
    src, tgt = token_list(source), token_list(target)
    inserts = [
        (i1, j1, j2, tgt[j1:j2])
        for op, i1, i2, j1, j2 in SequenceMatcher(None, src, tgt, autojunk=False).get_opcodes()
        if op == "insert"
    ]
    return "; ".join(
        f"target_word={' '.join(words)!r}; source_boundary={i1}; target_boundary={j1}"
        for i1, j1, _j2, words in inserts if words
    )


def punctuation_runs(text: str) -> list[str]:
    return [match.group(0) for match in REPEAT_PUNCT_RE.finditer(text or "")]


def pair_key(row: dict[str, str]) -> str:
    return row.get("pair_id") or row.get("item_id") or row.get("clean_id") or hashlib.sha256(
        (row.get("source_text", "") + "\0" + row.get("target_text", "")).encode("utf-8")
    ).hexdigest()


def canonical_row(row: dict[str, str]) -> dict[str, str]:
    out = dict(row)
    out["pair_id"] = pair_key(row)
    out["source"] = row.get("source_text", row.get("source", "")) or ""
    out["target"] = row.get("target_text", row.get("target", "")) or ""
    out["generation_tag"] = row.get("generation_tag", row.get("gen_tag", "")) or ""
    expected = (row.get("expected_GEC_tag") or row.get("expected_gec_tag")
                or row.get("expected_gec_tags") or row.get("primary_tag") or "")
    if expected.startswith("["):
        try:
            parsed = json.loads(expected)
            expected = "; ".join(str(item) for item in parsed) if isinstance(parsed, list) else str(parsed)
        except json.JSONDecodeError:
            pass
    out["expected_gec_tag"] = expected
    out["error_family"] = row.get("error_family", row.get("tag_family", "")) or ""
    out["final_output"] = row.get("final_output", row.get("final_pass", "")) or ""
    out["identity"] = row.get("identity", "") or str(out["source"] == out["target"])
    status = (row.get("prediction_status") or row.get("status") or "").strip().casefold()
    explicit_unavailable = status in {"unavailable", "not_run", "blocked", "error", "not available"}
    trace_fields_present = any(name in row for name in ("final_output", "final_pass", "pass_1"))
    out["_has_predictions"] = str(trace_fields_present and not explicit_unavailable)
    out["_has_complete_passes"] = str(
        all(f"pass_{i}" in row for i in range(1, 6)) and not explicit_unavailable
    )
    return out


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [canonical_row(row) for row in csv.DictReader(handle)]
    # Worker 1's contract is one row per pair. Fail closed on duplicate IDs so
    # duplicated long-form rows cannot inflate quotas or metrics.
    ids = [row["pair_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("predictions CSV contains duplicate pair_id values; expected one row per pair")
    return rows


def stable_rank(seed: int, group: str, row: dict[str, str]) -> str:
    payload = f"{seed}\0{group}\0{row['pair_id']}\0{row['source']}\0{row['target']}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def select_rows(rows: list[dict[str, str]], seed: int = 42) -> tuple[list[dict[str, str]], dict[str, tuple[int, int]]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        # Stratify on GEG's declared corruption tag. GEC correction tags are
        # retained for display, but may be inverse operations or templates.
        tag = row["generation_tag"] or "__MISSING_GENERATION_TAG__"
        if truthy(row.get("identity", "")) or row["source"] == row["target"]:
            groups["identity"].append(row)
        elif tag in PRONOUN_TAGS:
            direction = pronoun_direction(row["source"], row["target"])
            groups[f"pronoun:{direction}" if direction else f"pronoun_unresolved:{tag}"].append(row)
        elif tag in CASE_TAGS:
            groups[f"casing:{tag}"].append(row)
        elif tag in MISSING_TAGS:
            groups[f"missing_word:{tag}"].append(row)
        elif tag in MORPH_TAGS:
            groups[f"morphology:{tag}"].append(row)
        else:
            groups[f"other:{tag}"].append(row)

    chosen: dict[str, dict[str, str]] = {}
    counts: dict[str, tuple[int, int]] = {}
    for group, candidates in sorted(groups.items()):
        if group == "identity":
            quota = 250
        elif group.startswith("pronoun:"):
            quota = 100
        elif group.startswith("casing:") or group.startswith("missing_word:"):
            quota = 100
        elif group.startswith("morphology:"):
            quota = 75
        else:
            quota = 40
        ranked = sorted(candidates, key=lambda item: stable_rank(seed, group, item))
        picked = ranked[:quota]
        counts[group] = (len(candidates), len(picked))
        for row in picked:
            chosen[row["pair_id"]] = row
    # Every row, including unknown or missing declared tags, must be assigned.
    assigned = sum(len(items) for items in groups.values())
    if assigned != len(rows):
        raise ValueError(f"SME selector assigned {assigned} of {len(rows)} rows")
    return [chosen[key] for key in sorted(chosen)], counts


def derive_detail(row: dict[str, str]) -> str:
    tag = row["generation_tag"] or "__MISSING_GENERATION_TAG__"
    if tag in PRONOUN_TAGS:
        return f"direction={pronoun_direction(row['source'], row['target']) or 'unresolved from token diff'}"
    if tag in CASE_TAGS:
        detail = capitalization_detail(row["source"], row["target"])
        return detail or "case position unresolved from token diff"
    if tag in MISSING_TAGS:
        detail = missing_word_detail(row["source"], row["target"])
        return detail or "no source-to-target insertion found"
    if tag in MORPH_TAGS:
        return "lemma metadata unavailable" if not row.get("morphology_lemma") else (
            f"lemma metadata={row['morphology_lemma']!r}; output-form scoring requires frozen morphology mapping"
        )
    return ""


def final_failures(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    failures = []
    for row in rows:
        final = row["final_output"]
        if not truthy(row.get("_has_predictions", "")):
            continue
        identity = truthy(row.get("identity", "")) or row["source"] == row["target"]
        if (identity and final == row["target"]) or (not identity and final == row["target"]):
            continue
        family = "identity" if identity else (row["generation_tag"] or "__MISSING_GENERATION_TAG__")
        failures.append({
            "pair_id": row["pair_id"], "focus_group": family,
            "generation_tag": row["generation_tag"], "expected_gec_tag": row["expected_gec_tag"],
            "source": row["source"], "target": row["target"],
            **{f"pass_{i}": row.get(f"pass_{i}", "") for i in range(1, 6)},
            "final_output": final,
            "failure_reason": "unnecessary_identity_change" if identity else "final_output_not_exact_target",
            "derived_detail": derive_detail(row),
        })
    return failures


def pass_summary(rows: list[dict[str, str]]) -> tuple[str, str]:
    with_passes = [
        r for r in rows if truthy(r.get("_has_complete_passes", "")) and r["target"]
    ]
    if not with_passes:
        return "unavailable (no complete pass_1..pass_5 traces)", "unavailable (no complete pass_1..pass_5 traces)"
    degraded = 0
    punctuation_growth = 0
    for row in with_passes:
        passes = [row["source"]] + [row[f"pass_{i}"] for i in range(1, 6)]
        if any(passes[i - 1] == row["target"] and passes[i] != row["target"] for i in range(1, 6)):
            degraded += 1
        if any(
            len(punctuation_runs(passes[i])) > len(punctuation_runs(passes[i - 1]))
            or max(map(len, punctuation_runs(passes[i])), default=0)
            > max(map(len, punctuation_runs(passes[i - 1])), default=0)
            for i in range(1, 6)
        ):
            punctuation_growth += 1
    return f"{degraded}/{len(with_passes)}", f"{punctuation_growth}/{len(with_passes)}"


def taxonomy_ids(path: Path) -> list[str]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [item["id"] for item in payload.get("tags", [])]


def write_report(report_path: Path, input_path: Path, rows: list[dict[str, str]] | None,
                 selected: list[dict[str, str]] | None, counts: dict[str, tuple[int, int]] | None,
                 missing_input: bool, block_reason: str = "raw predictions unavailable") -> None:
    all_tags = taxonomy_ids(TAXONOMY)
    if missing_input:
        report_path.write_text(
            "# FILLY GEC SME-Focus Diagnostics\n\n"
            "**Status: BLOCKED — diagnostics not run.** The frozen test artifact is access-denied, "
            f"and {block_reason}. No scores "
            "or failures are asserted.\n\n"
            f"- Predictions input: `{input_path}`\n"
            "- Checkpoint: `Filly/best.pt`; SHA256 `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`.\n"
            "- Expected frozen test SHA256 from the historical Phase-10 R3 report "
            "(not directly verified in this run): "
            "`999d7007ca9bae8a9fbfdb623a603e9163c3044b3f1741a237442a8d35fca94f`; "
            "the artifact itself could not be read for current-run verification.\n"
            f"- Frozen test artifact: `{TEST_ARTIFACT}` (access-denied; no rows read)\n"
            "- Artifact verification details: [GEC_EVALUATION_INVESTIGATOR.md](GEC_EVALUATION_INVESTIGATOR.md).\n"
            f"- Historical inventory only: 150,000 rows (124,500 errorful; 25,500 identity); this is "
            "not the current run's evaluated population.\n"
            f"- Registered correction tags available locally: {len(all_tags)}/39.\n"
            "- Deterministic selector: seed 42; 100 per each observed pronoun direction; 100 per "
            "casing tag; 100 missing-word; 75 per each of 8 morphology tags; 40 per other tag; "
            "250 identity rows. Short strata are taken in full.\n"
            "- Pronoun direction, capitalization position, and missing-word position are derived "
            "from source/target token diffs when predictions exist. Proper-noun status and "
            "subject/object roles are not inferred from text alone.\n"
            "- Intended-edit correction is not scored by this consumer; exact match is not used "
            "as a substitute for it.\n"
            "- Morphology lemma preservation requires morphology provenance plus the frozen "
            "morphology mapping; it is unavailable in the present blocked artifact.\n"
            "- Five-pass degradation and repeated-punctuation growth: unavailable without test "
            "prediction traces. A separate prior checkpoint probe documented punctuation "
            "amplification examples in `backend/reports/capitalization_investigation.md`; those "
            "are not counts from this test set.\n\n"
            "No predictions were available, so the companion failures CSV contains only its "
            "header. SME findings determine diagnostic priority only; they are not GEC labels.\n",
            encoding="utf-8",
        )
        return

    assert rows is not None and selected is not None and counts is not None
    pass_degraded, punct_growth = pass_summary(selected)
    with_output = [r for r in selected if truthy(r.get("_has_predictions", ""))]
    exact = sum(r["final_output"] == r["target"] for r in with_output)
    lines = [
        "# FILLY GEC SME-Focus Diagnostics", "",
        "**Status: PREDICTIONS CONSUMED; diagnostic selection is bounded and deterministic.**",
        "", f"- Predictions input: `{input_path}`", f"- Raw pair rows: {len(rows)}",
        f"- Selected unique rows: {len(selected)} (seed 42)",
        f"- Selected rows with prediction outputs: {len(with_output)}",
        f"- Exact source-to-target matches among selected outputs: {exact}/{len(with_output)} "
        f"({exact / len(with_output):.4%})" if with_output else "- Exact match: unavailable (no final outputs)",
        f"- Five-pass exact-match degradation: {pass_degraded}",
        f"- Repeated-punctuation growth across passes: {punct_growth}",
        "", "## Deterministic strata", "", "| Stratum | Available | Selected |", "|---|---:|---:|",
    ]
    for group, (available, picked) in sorted(counts.items()):
        lines.append(f"| `{group}` | {available} | {picked} |")
    lines.extend([
        "", "## Interpretation limits", "",
        "Pronoun directions and missing-word positions come from actual source/target token diffs. "
        "Case position is a deterministic token-context label; it does not identify proper nouns. "
        "Subject/object roles are not inferred. Morphology lemma preservation remains unavailable "
        "unless provenance and the frozen morphology mapping are present. This consumer does not "
        "compute intended-edit correction; exact match is not used as its substitute. SME judgments "
        "only prioritize these strata.", "",
    ])
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--failures", type=Path, default=DEFAULT_FAILURES)
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.failures.parent.mkdir(parents=True, exist_ok=True)
    missing = not args.input.is_file()
    if missing:
        rows = selected = None
        counts = None
        failures: list[dict[str, str]] = []
    else:
        rows = load_rows(args.input)
        selected, counts = select_rows(rows)
        predictions_available = any(truthy(row.get("_has_predictions", "")) for row in rows)
        missing = not rows or not predictions_available
        failures = final_failures(selected) if predictions_available else []
    reason = "raw predictions file is not present at the configured path" if not args.input.is_file() else (
        "the raw predictions file has no rows" if not rows else "raw prediction outputs are unavailable in its rows"
    )
    write_report(args.report, args.input, rows, selected, counts, missing, reason)
    with args.failures.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FAILURE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(failures)
    return 2 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
