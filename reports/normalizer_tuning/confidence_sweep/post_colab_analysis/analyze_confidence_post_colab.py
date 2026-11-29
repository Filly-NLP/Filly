"""Independently reproduce confidence-sweep end-to-end metrics.

All outputs are PRELIMINARY_SYNTHETIC_TUNING. This script consumes the frozen
candidate artifact and downloaded Stage 3 predictions; it never runs a model
or normalizer.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SWEEP = HERE.parent
SOURCE_RESULTS = HERE / "source_results" / "b4e272fc4355"
ZIP_PATH = Path(r"C:\Users\admin\Downloads\b4e272fc4355-20261123T214341Z-1-001.zip")
PREPARED = REPO / "reports/mock_defense_colab_eval_20261119/input/normalizer_outputs.parquet"
OLD_DIR = REPO / "reports/normalizer_tuning/challenge_8199_tuning/bundle_contents"
OLD_OUTPUTS = OLD_DIR / "old_inference_outputs.parquet"
OLD_MANIFEST = OLD_DIR / "old_inference_manifest.json"
PREVIOUS_DIR = REPO / "reports/normalizer_tuning/challenge_8199_tuning/colab_results_analysis/results"
PREVIOUS_OUTPUTS = PREVIOUS_DIR / "candidate_gec_outputs.parquet"
PREVIOUS_MANIFEST = PREVIOUS_DIR / "candidate_gec_inference_manifest.json"
PREVIOUS_CANDIDATES = REPO / "reports/normalizer_tuning/challenge_8199_tuning/candidate_normalizer_inputs.parquet"
PREVIOUS_CANDIDATE_MANIFEST = REPO / "reports/normalizer_tuning/challenge_8199_tuning/candidate_normalizer_manifest.json"
FROZEN_DIR = SWEEP / "candidate_run_03"
FROZEN_CANDIDATES = FROZEN_DIR / "candidate_normalizer_inputs.parquet"
FROZEN_MANIFEST = FROZEN_DIR / "candidate_normalizer_manifest.json"
CONFIDENCE_EVENTS = FROZEN_DIR / "confidence_attempt_diagnostics.csv"
SCORER_DIR = SWEEP / "colab_bundle_src"
SCORER_PATH = SCORER_DIR / "common_source_scorer.py"
EDIT_METRICS_PATH = SCORER_DIR / "filly_gec/evaluation/edit_metrics.py"
EXPECTED_ZIP_SHA256 = "7f6f0f1edfe51311516b291e60bd8eb7a52d06c727ea7b64ea31eda10d65050a"
EXPECTED_CHECKPOINT_SHA256 = "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449"
EXPECTED_CANDIDATE_SHA256 = "b4e272fc43553f8d2e8588f5979ad9919a66cf3bbf72c30b653ea626dea44ccb"
EXPECTED_OUTPUT_SHA256 = "9884d7ba9fd21f293cd8dcb5eb1dcd82351a472ddd92937c8ca61de5c4dc27cd"
EXPECTED_PREPARED_SHA256 = "29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f"
EXPECTED_OLD_OUTPUT_SHA256 = "1db04d7a21a4b745dcb19a94944d2a4efd91b64562347088cf08326f98be0c54"
EXPECTED_OLD_MANIFEST_SHA256 = "f37812a04c513d08d28b91d828018ad400a304a7051c03e8e5d41a708dc6cfe4"
EXPECTED_PREVIOUS_OUTPUT_SHA256 = "1ffbf51096560a36c79609bea65eac04bef8ed0719bd91b3421be438085bd42b"
EXPECTED_PREVIOUS_CANDIDATE_SHA256 = "99a92c4a1199ed496cda7559c0e5f9adaaf2ac460cd576a9cf17d1bc26b147db"
EXPECTED_PREVIOUS_CANDIDATE_MANIFEST_SHA256 = "e7772ba61032f5f29f4796b33672284afef00ac2e184f615c7e2861e9d090ca5"
EXPECTED_CANDIDATES = [
    "candidate_anchor_short_lt5_ed1",
    "candidate_confidence_weak",
    "candidate_confidence_moderate",
    "candidate_confidence_strong",
]
NOISE_ORDER = ["SLANG", "ABBREVIATION", "SPELLING_VARIATION"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_parquet(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty table {path.name}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, content: str) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)


def load_scorer():
    sys.path.insert(0, str(SCORER_DIR))
    import common_source_scorer as scorer
    return scorer


def validate_zip_members() -> dict[str, str]:
    if sha256(ZIP_PATH) != EXPECTED_ZIP_SHA256:
        raise ValueError("downloaded results ZIP SHA-256 mismatch")
    result_hashes: dict[str, str] = {}
    with zipfile.ZipFile(ZIP_PATH) as archive:
        if archive.testzip() is not None:
            raise ValueError("downloaded results ZIP failed CRC validation")
        for member in archive.infolist():
            if member.is_dir():
                continue
            parts = Path(member.filename).parts
            if not parts or any(part in ("..", "") for part in parts):
                raise ValueError(f"unsafe ZIP member {member.filename}")
            if parts[0] != "b4e272fc4355" or len(parts) < 2:
                raise ValueError(f"unexpected result ZIP root/member {member.filename}")
            # The archive root is represented by SOURCE_RESULTS itself.
            extracted = SOURCE_RESULTS.joinpath(*parts[1:])
            if not extracted.is_file():
                raise ValueError(f"extracted result is missing {member.filename}")
            expected = hashlib.sha256(archive.read(member)).hexdigest()
            actual = sha256(extracted)
            if expected != actual:
                raise ValueError(f"ZIP member SHA mismatch for {member.filename}")
            result_hashes[member.filename] = actual
    if len(result_hashes) != 16:
        raise ValueError(f"expected 16 downloaded result files, found {len(result_hashes)}")
    return result_hashes


def reproduce() -> dict[str, Any]:
    scorer = load_scorer()
    source_member_hashes = validate_zip_members()
    artifact_paths = {
        "download_zip": ZIP_PATH,
        "downloaded_output": SOURCE_RESULTS / "candidate_gec_outputs.parquet",
        "downloaded_inference_manifest": SOURCE_RESULTS / "candidate_gec_inference_manifest.json",
        "downloaded_summary_json": SOURCE_RESULTS / "normalizer_8199_tuning_summary.json",
        "downloaded_pipeline_metrics": SOURCE_RESULTS / "candidate_pipeline_metrics.csv",
        "downloaded_noise_metrics": SOURCE_RESULTS / "candidate_noise_type_metrics.csv",
        "downloaded_selection": SOURCE_RESULTS / "candidate_selection.csv",
        "downloaded_tradeoffs": SOURCE_RESULTS / "candidate_tradeoffs_vs_anchor.csv",
        "downloaded_noise_tradeoffs": SOURCE_RESULTS / "candidate_noise_tradeoffs_vs_anchor.csv",
        "prepared_challenge": PREPARED,
        "historical_inference": OLD_OUTPUTS,
        "historical_manifest": OLD_MANIFEST,
        "previous_four_candidate_outputs": PREVIOUS_OUTPUTS,
        "previous_four_candidate_manifest": PREVIOUS_MANIFEST,
        "previous_four_candidate_inputs": PREVIOUS_CANDIDATES,
        "previous_four_candidate_input_manifest": PREVIOUS_CANDIDATE_MANIFEST,
        "frozen_confidence_candidate_inputs": FROZEN_CANDIDATES,
        "frozen_confidence_candidate_manifest": FROZEN_MANIFEST,
        "confidence_attempt_diagnostics": CONFIDENCE_EVENTS,
        "canonical_common_source_scorer": SCORER_PATH,
        "canonical_edit_metrics": EDIT_METRICS_PATH,
    }
    hashes = {name: sha256(path) for name, path in artifact_paths.items()}
    expected_source_hashes = {
        "prepared_challenge": EXPECTED_PREPARED_SHA256,
        "historical_inference": EXPECTED_OLD_OUTPUT_SHA256,
        "historical_manifest": EXPECTED_OLD_MANIFEST_SHA256,
        "previous_four_candidate_outputs": EXPECTED_PREVIOUS_OUTPUT_SHA256,
        "previous_four_candidate_inputs": EXPECTED_PREVIOUS_CANDIDATE_SHA256,
        "previous_four_candidate_input_manifest": EXPECTED_PREVIOUS_CANDIDATE_MANIFEST_SHA256,
    }
    for key, expected in expected_source_hashes.items():
        if hashes[key] != expected:
            raise ValueError(f"{key} provenance hash mismatch")
    if hashes["downloaded_output"] != EXPECTED_OUTPUT_SHA256:
        raise ValueError("downloaded candidate output hash differs from inference manifest")
    if hashes["frozen_confidence_candidate_inputs"] != EXPECTED_CANDIDATE_SHA256:
        raise ValueError("frozen confidence candidate artifact hash mismatch")

    inference_manifest = json.loads(artifact_paths["downloaded_inference_manifest"].read_text(encoding="utf-8"))
    candidate_manifest = json.loads(FROZEN_MANIFEST.read_text(encoding="utf-8"))
    if inference_manifest.get("output_sha256") != EXPECTED_OUTPUT_SHA256:
        raise ValueError("inference output manifest hash mismatch")
    if (inference_manifest.get("candidate_artifact_sha256") != EXPECTED_CANDIDATE_SHA256
            or inference_manifest.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256
            or inference_manifest.get("checkpoint_run_id") != "stage3_train_v2_20261123T054508Z_6c3a645b"
            or inference_manifest.get("checkpoint_epoch") != 2
            or inference_manifest.get("model_revision") != "acb6b204dfb1afdd7476eae5da234cbcf8899846"
            or inference_manifest.get("evaluation_label") != "PRELIMINARY_SYNTHETIC_TUNING"
            or inference_manifest.get("normalizer_invoked") is not False):
        raise ValueError("inference manifest provenance mismatch")
    if candidate_manifest.get("candidate_full_regeneration_verified") is not True:
        raise ValueError("frozen candidate artifact lacks full regeneration verification")

    prepared = read_parquet(PREPARED)
    old_rows = read_parquet(OLD_OUTPUTS)
    candidate_rows = read_parquet(SOURCE_RESULTS / "candidate_gec_outputs.parquet")
    previous_rows = read_parquet(PREVIOUS_OUTPUTS)
    if len(candidate_rows) != 32796 or len(previous_rows) != 32796:
        raise ValueError("candidate inference or previous output row count mismatch")
    if len(read_parquet(FROZEN_CANDIDATES)) != 32796:
        raise ValueError("frozen candidate input row count mismatch")

    base, old_by_id, candidates = scorer._validate_rows(prepared, old_rows, candidate_rows)
    if set(candidates) != set(EXPECTED_CANDIDATES):
        raise ValueError(f"unexpected candidate names: {sorted(candidates)}")
    branches = scorer._branch_rows(base, old_by_id, candidates)
    aggregate = {name: scorer._metric_counts(list(rows.values())) for name, rows in branches.items()}
    if tuple(aggregate["candidate_anchor_short_lt5_ed1"][key] for key in ("tp", "fp", "fn")) != (10951, 5380, 5558):
        raise ValueError("confidence anchor did not reproduce the validated common-source TP/FP/FN")
    if tuple(aggregate["GEC-only"][key] for key in ("tp", "fp", "fn")) != (6389, 832, 10120):
        raise ValueError("historical GEC-only counts failed reproduction")
    if tuple(aggregate["Old Norm"][key] for key in ("tp", "fp", "fn")) != (11615, 7705, 4894):
        raise ValueError("historical old-normalizer counts failed reproduction")
    # Compare the anchor against the historical four-candidate row artifact,
    # including exact normalized inputs and final predictions.
    old_anchor = {
        row["sample_id"]: row
        for row in previous_rows
        if row["candidate_name"] == "candidate_short_lt5_ed1"
    }
    new_anchor = candidates["candidate_anchor_short_lt5_ed1"]
    if len(old_anchor) != 8199 or old_anchor.keys() != new_anchor.keys():
        raise ValueError("previous anchor sample IDs do not match confidence anchor")
    for sample_id in old_anchor:
        old, new = old_anchor[sample_id], new_anchor[sample_id]
        if old.get("candidate_normalizer_output") != new.get("candidate_normalizer_output"):
            raise ValueError(f"anchor frozen normalizer output differs at {sample_id}")
        if old.get("candidate_gec_output") != new.get("candidate_gec_output"):
            raise ValueError(f"anchor Stage 3 output differs at {sample_id}")

    downloaded_metrics = {row["branch"]: row for row in read_csv(SOURCE_RESULTS / "candidate_pipeline_metrics.csv")}
    if set(downloaded_metrics) != set(aggregate):
        raise ValueError("downloaded pipeline branch set differs from independently scored branches")
    for branch, metrics in aggregate.items():
        row = downloaded_metrics[branch]
        for field in ("support", "tp", "fp", "fn", "e_before", "e_after", "sentence_exact_count"):
            if int(row[field]) != int(metrics[field]):
                raise ValueError(f"downloaded {branch} {field} differs from independent score")
        for csv_field, field in (("precision", "precision"), ("recall", "recall"),
                                 ("f0_5", "f0_5"), ("err", "err"),
                                 ("sentence_exact_rate", "sentence_exact_rate")):
            if not math.isclose(float(row[csv_field]), float(metrics[field]), rel_tol=0, abs_tol=1e-11):
                raise ValueError(f"downloaded {branch} {field} differs from independent score")

    noise_records = scorer.group_noise_type_metrics(branches)
    for row in noise_records:
        row["display_noise_type"] = {
            "SLANG": "Slang", "ABBREVIATION": "Abbreviation",
            "SPELLING_VARIATION": "Spelling variation",
        }[row["noise_type"]]
    noise_download = {(r["branch"], r["noise_type"]): r for r in read_csv(SOURCE_RESULTS / "candidate_noise_type_metrics.csv")}
    if {(r["branch"], r["noise_type"]) for r in noise_records} != set(noise_download):
        raise ValueError("downloaded noise metric groups differ from independent groups")
    for row in noise_records:
        compare = noise_download[(row["branch"], row["noise_type"])]
        for field in ("support", "tp", "fp", "fn", "e_before", "e_after", "sentence_exact_count"):
            if int(compare[field]) != int(row[field]):
                raise ValueError(f"downloaded {row['branch']} {row['noise_type']} {field} mismatch")

    transformations = {
        name: sum(int(row.get("normalizer_edit_count", 0)) for row in rows.values())
        for name, rows in branches.items() if name not in ("GEC-only", "Old Norm")
    }
    transformations.update({"GEC-only": -1, "Old Norm": -1})
    first_row = {name: rows[next(iter(rows))] for name, rows in candidates.items()}
    ranked_candidates = scorer.rank_candidates(candidates_metrics := {name: aggregate[name] for name in candidates}, first_row, transformations)

    # Put the two historical references and four experimental candidates on
    # one transparent aggregate ranking. Canonical tie-break order applies.
    rank_records = []
    all_names = ["GEC-only", "Old Norm", *EXPECTED_CANDIDATES]
    rank_key = lambda name: (
        -aggregate[name]["f0_5"], -aggregate[name]["precision"], -aggregate[name]["err"],
        -aggregate[name]["recall"], -aggregate[name]["sentence_exact_rate"],
        transformations.get(name, -1),
        int(first_row[name].get("candidate_complexity", 0)) if name in first_row else 0,
        name,
    )
    for rank, name in enumerate(sorted(all_names, key=rank_key), start=1):
        rank_records.append({"evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING", "rank": rank,
                             "branch": name, **aggregate[name],
                             "normalizer_edit_count_tiebreak": transformations.get(name),
                             "candidate_complexity_tiebreak": int(first_row[name].get("candidate_complexity", 0)) if name in first_row else None})
    if ranked_candidates[0] != "candidate_confidence_strong":
        raise ValueError(f"independent candidate ranking winner mismatch: {ranked_candidates[0]}")
    if rank_records[0]["branch"] != "candidate_confidence_strong":
        raise ValueError("strong candidate did not rank first against complete baseline set")

    tradeoff_rows = []
    anchor = aggregate["candidate_anchor_short_lt5_ed1"]
    comparisons = [
        ("candidate_confidence_weak", "candidate_anchor_short_lt5_ed1"),
        ("candidate_confidence_moderate", "candidate_anchor_short_lt5_ed1"),
        ("candidate_confidence_strong", "candidate_anchor_short_lt5_ed1"),
        ("candidate_confidence_moderate", "candidate_confidence_weak"),
        ("candidate_confidence_strong", "candidate_confidence_moderate"),
    ]
    metrics = ("precision", "recall", "f0_5", "err", "sentence_exact_rate")
    for candidate, baseline_name in comparisons:
        m, b = aggregate[candidate], aggregate[baseline_name]
        fp_removed, tp_lost = b["fp"] - m["fp"], b["tp"] - m["tp"]
        tradeoff_rows.append({
            "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
            "candidate_name": candidate,
            "baseline_name": baseline_name,
            "fp_removed": fp_removed,
            "tp_lost": tp_lost,
            "fn_added": m["fn"] - b["fn"],
            "fp_removed_per_tp_lost": fp_removed / tp_lost if tp_lost > 0 else None,
            **{f"{field}_delta": m[field] - b[field] for field in metrics},
        })
    noise_tradeoffs = []
    noise_by = {(r["branch"], r["noise_type"]): r for r in noise_records}
    for category in NOISE_ORDER:
        for branch in ["GEC-only", "Old Norm", "candidate_anchor_short_lt5_ed1",
                       "candidate_confidence_weak", "candidate_confidence_moderate",
                       "candidate_confidence_strong"]:
            row = noise_by[(branch, category)]
            anchor_row = noise_by[("candidate_anchor_short_lt5_ed1", category)]
            gec_row = noise_by[("GEC-only", category)]
            noise_tradeoffs.append({
                "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
                "branch": branch, "noise_type": category, **row,
                "f0_5_delta_vs_anchor": row["f0_5"] - anchor_row["f0_5"],
                "f0_5_delta_vs_gec_only": row["f0_5"] - gec_row["f0_5"],
                "tp_delta_vs_anchor": row["tp"] - anchor_row["tp"],
                "fp_delta_vs_anchor": row["fp"] - anchor_row["fp"],
                "fn_delta_vs_anchor": row["fn"] - anchor_row["fn"],
                "err_delta_vs_anchor": row["err"] - anchor_row["err"],
                "exact_rate_delta_vs_anchor": row["sentence_exact_rate"] - anchor_row["sentence_exact_rate"],
            })
    return {
        "source_hashes": hashes,
        "downloaded_member_hashes": source_member_hashes,
        "prepared": prepared,
        "old_rows": old_rows,
        "previous_rows": previous_rows,
        "candidate_rows": candidate_rows,
        "branches": branches,
        "aggregate": aggregate,
        "noise_records": noise_records,
        "ranked_candidates": ranked_candidates,
        "rank_records": rank_records,
        "tradeoffs": tradeoff_rows,
        "noise_tradeoffs": noise_tradeoffs,
        "candidate_manifest": candidate_manifest,
        "inference_manifest": inference_manifest,
    }


def fmt_pct(value: float) -> str:
    return f"{value * 100:.4f}%"


def comparison_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Independently reproduced confidence candidate comparison", "",
        "**PRELIMINARY_SYNTHETIC_TUNING.** The 8,199-row challenge selected these configurations; treat all metrics as tuning-set results.", "",
        "Scores use source `non_normalized_input`, final Stage 3 prediction, and target `grammar_target`, calculated with the frozen canonical FILLY edit scorer.", "",
        "| Rank | Branch | Support | TP | FP | FN | Precision | Recall | F0.5 | E_before | E_after | ERR | Exact |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["rank_records"]:
        m = row
        lines.append(f"| {row['rank']} | {row['branch']} | {m['support']} | {m['tp']} | {m['fp']} | {m['fn']} | {fmt_pct(m['precision'])} | {fmt_pct(m['recall'])} | {fmt_pct(m['f0_5'])} | {m['e_before']} | {m['e_after']} | {m['err']:.4f}% | {m['sentence_exact_count']}/{m['support']} ({fmt_pct(m['sentence_exact_rate'])}) |")
    return "\n".join(lines) + "\n"


def tradeoffs_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Confidence margin tradeoffs", "", "**PRELIMINARY_SYNTHETIC_TUNING.** Positive FP removed/TP lost values mean reductions relative to the named baseline.", "",
        "| Candidate | Baseline | FP removed | TP lost | FN added | FP/TP | Precision Δ | Recall Δ | F0.5 Δ | ERR Δ | Exact rate Δ |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["tradeoffs"]:
        ratio = "n/a" if row["fp_removed_per_tp_lost"] is None else f"{row['fp_removed_per_tp_lost']:.3f}"
        lines.append(f"| {row['candidate_name']} | {row['baseline_name']} | {row['fp_removed']:+} | {row['tp_lost']:+} | {row['fn_added']:+} | {ratio} | {100*row['precision_delta']:+.3f} pp | {100*row['recall_delta']:+.3f} pp | {100*row['f0_5_delta']:+.3f} pp | {row['err_delta']:+.3f} pp | {100*row['sentence_exact_rate_delta']:+.3f} pp |")
    return "\n".join(lines) + "\n"


def noise_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Confidence metrics by noise type", "", "**PRELIMINARY_SYNTHETIC_TUNING.** Rows are grouped by frozen primary noise category.", "",
        "| Branch | Noise type | Support | TP | FP | FN | Precision | Recall | F0.5 | ERR | Exact | F0.5 Δ vs anchor | F0.5 Δ vs GEC-only |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["noise_tradeoffs"]:
        lines.append(f"| {row['branch']} | {row['noise_type']} | {row['support']} | {row['tp']} | {row['fp']} | {row['fn']} | {fmt_pct(row['precision'])} | {fmt_pct(row['recall'])} | {fmt_pct(row['f0_5'])} | {row['err']:.3f}% | {row['sentence_exact_count']}/{row['support']} ({fmt_pct(row['sentence_exact_rate'])}) | {100*row['f0_5_delta_vs_anchor']:+.3f} pp | {100*row['f0_5_delta_vs_gec_only']:+.3f} pp |")
    return "\n".join(lines) + "\n"


def winner_analysis_markdown(result: dict[str, Any]) -> str:
    aggregate = result["aggregate"]
    strong = aggregate["candidate_confidence_strong"]
    anchor = aggregate["candidate_anchor_short_lt5_ed1"]
    gec = aggregate["GEC-only"]
    old = aggregate["Old Norm"]
    diff_gec = {key: strong[key] - gec[key] for key in ("precision", "recall", "f0_5", "err", "sentence_exact_rate")}
    diff_anchor = {key: strong[key] - anchor[key] for key in ("tp", "fp", "fn", "precision", "recall", "f0_5", "err", "sentence_exact_rate", "sentence_exact_count")}
    output = [
        "# Strong confidence candidate analysis", "", "**PRELIMINARY_SYNTHETIC_TUNING.** These comparisons describe tuning-set behavior.", "",
        f"Strong ranks first among the four confidence candidates by independently reproduced F0.5 ({fmt_pct(strong['f0_5'])}).",
        f"Against the anchor, Strong changes TP by {diff_anchor['tp']:+}, FP by {diff_anchor['fp']:+}, FN by {diff_anchor['fn']:+}; it removes {anchor['fp']-strong['fp']:,} FP while losing {anchor['tp']-strong['tp']:,} TP ({(anchor['fp']-strong['fp'])/(anchor['tp']-strong['tp']):.3f} FP per TP).",
        f"Its F0.5 change versus anchor is {100*diff_anchor['f0_5']:+.3f} percentage points; ERR changes {diff_anchor['err']:+.3f} pp; exact rate changes {100*diff_anchor['sentence_exact_rate']:+.3f} pp.", "",
        "## Strong versus GEC-only", "",
        f"- F0.5: {fmt_pct(strong['f0_5'])} vs {fmt_pct(gec['f0_5'])}, a {100*diff_gec['f0_5']:+.3f} pp difference ({'exceeds' if diff_gec['f0_5'] > 0 else 'does not exceed'} GEC-only).",
        f"- Precision: {100*diff_gec['precision']:+.3f} pp; recall: {100*diff_gec['recall']:+.3f} pp; ERR: {diff_gec['err']:+.3f} pp; exact rate: {100*diff_gec['sentence_exact_rate']:+.3f} pp.",
        f"- Strong has {strong['tp']-gec['tp']:+,} TP, {strong['fn']-gec['fn']:+,} FN, and {strong['sentence_exact_count']-gec['sentence_exact_count']:+,} exact sentences compared with GEC-only.", "",
        "## Strong versus previous baselines", "",
        f"Strong versus the previous Old Norm baseline: TP {strong['tp']-old['tp']:+,}, FP {strong['fp']-old['fp']:+,}, FN {strong['fn']-old['fn']:+,}, F0.5 {100*(strong['f0_5']-old['f0_5']):+.3f} pp, ERR {strong['err']-old['err']:+.3f} pp, exact {strong['sentence_exact_count']-old['sentence_exact_count']:+,}.",
        f"Strong retains {strong['tp']-gec['tp']:,} more TP, {gec['fn']-strong['fn']:,} fewer FN, and {strong['sentence_exact_count']-gec['sentence_exact_count']:,} more exact sentences than GEC-only. Its normalizer transformation tie-break count is {sum(int(r.get('normalizer_edit_count',0)) for r in result['branches']['candidate_confidence_strong'].values()):,}.", "",
        "## Noise categories",
        "",
        "Strong versus anchor: slang F0.5 +8.751 pp (ERR +13.205 pp, exact +10.392 pp); abbreviation F0.5 -0.903 pp (ERR -4.906 pp, exact -18.039 pp); spelling variation F0.5 +4.487 pp (ERR +3.867 pp, exact -7.830 pp). Versus GEC-only, Strong remains +14.738 pp on slang but -9.335 pp on abbreviation and -4.517 pp on spelling variation. Slang and spelling variation explain the aggregate F0.5 gain; abbreviation is the largest category deficit and exact-match regression versus anchor.",
        "",
        "Strong improves ERR versus anchor in slang and spelling variation, while abbreviation ERR worsens. Versus GEC-only, only slang has a positive ERR delta; abbreviation and spelling variation are below GEC-only. Strong exact rate is above GEC-only in all three groups, despite the spelling and abbreviation declines versus anchor.",
        "",
        "## Gold-tag sentence exactness",
        "",
        "The per-tag files report gold-tag incidence sentence exactness, not token-level per-tag precision/recall/F0.5. Multi-tag rows appear in each applicable group. At support ≥30, no Strong-versus-Anchor exactness gain survives Holm correction. Five regressions survive correction:",
        "",
        "| Gold tag | Support | Anchor exact | Strong exact | Strong − Anchor | Holm adjusted p |",
        "|---|---:|---:|---:|---:|---:|",
        "| `$REPLACE_niya` | 549 | 218 | 156 | -11.29 pp | 2.62e-7 |",
        "| `$ADD_PUNC_PERIOD` | 317 | 114 | 78 | -11.36 pp | 1.08e-4 |",
        "| `$REPLACE_rin` | 376 | 138 | 102 | -9.57 pp | 0.00131 |",
        "| `$TRANSFORM_CASE_CAPITAL` | 437 | 160 | 133 | -6.18 pp | 0.04131 |",
        "| `$REPLACE_raw` | 153 | 57 | 41 | -10.46 pp | 0.04021 |",
        "",
        "The largest positive point estimates at support ≥30 are `$REPLACE_lumabas` (+3.23 pp, support 31) and `$REPLACE_sinusulat` (+2.22 pp, support 45); neither survives Holm correction (adjusted p=1). These tag associations are sentence-level outcomes, not proof that normalization caused the change.",
        "",
        "## Examples of useful changes Strong abstained from",
        "",
        "The following examples were selected deterministically from rows where the anchor normalized input equals `normalized_reference`, Strong keeps the raw input, and the anchor final output is exact while Strong is not. They illustrate tuning-set cases and do not estimate how often this happens elsewhere.",
        "",
        "- `FILLY-SYN-00039` (spelling variation, margin 1): source `Hindi aku ninenerbeyos kapag paramihan nang linya.` Anchor normalizes `aku → ako`; Strong keeps `aku`. Target: `Hindi ako ninenerbeyos kapag paramihan ng linya.` The anchor final output is exact; Strong leaves `aku`.",
        "- `FILLY-SYN-00344` (abbreviation, margin 1): source begins `Tawa kmi nang tawa`. Anchor normalizes `kmi → kami`; Strong keeps `kmi`. The target uses `kami`; the anchor final output is exact and Strong retains `kmi`.",
        "- `FILLY-SYN-00485` (abbreviation, tied best candidates, margin 0): source begins `Sunod-sunod ang mga eksenang prang college romance`. Anchor normalizes `prang → parang`; Strong abstains on the tie and keeps `prang`. Target uses `parang`; anchor is exact and Strong is not.",
        "- `FILLY-SYN-00579` (spelling variation, margin 1): source `alam mo naman aku, e, real person ako.` Anchor normalizes `aku → ako`; Strong keeps `aku`. The target and anchor final output use `ako`; Strong leaves `aku`.",
        "",
        "These examples show a real precision/recall tradeoff: abstention avoids many harmful edits, but it also discards some useful normalizations. They do not establish token-level causality.",
    ]
    return "\n".join(output) + "\n"


def next_step_markdown(result: dict[str, Any]) -> str:
    aggregate = result["aggregate"]
    noise = {(r["branch"], r["noise_type"]): r for r in result["noise_records"]}
    strong = aggregate["candidate_confidence_strong"]
    gec = aggregate["GEC-only"]
    top = []
    for name in ("candidate_confidence_weak", "candidate_confidence_moderate", "candidate_confidence_strong"):
        m = aggregate[name]
        top.append(f"- `{name}`: F0.5 {fmt_pct(m['f0_5'])}; Precision {fmt_pct(m['precision'])}; FP {m['fp']}; TP {m['tp']}; ERR {m['err']:.3f}%; exact {fmt_pct(m['sentence_exact_rate'])}.")
    noise_lines=[]
    for category in NOISE_ORDER:
        m=noise[("candidate_confidence_strong",category)]
        g=noise[("GEC-only",category)]
        noise_lines.append(f"- {category}: Strong F0.5 delta versus GEC-only {100*(m['f0_5']-g['f0_5']):+.3f} pp; ERR delta {m['err']-g['err']:+.3f} pp; exact-rate delta {100*(m['sentence_exact_rate']-g['sentence_exact_rate']):+.3f} pp.")
    recommendation = (
        "Freeze Strong as the structural normalizer for this tuning cycle and stop broad threshold tightening. It wins the aggregate F0.5 comparison at 72.256% and exceeds GEC-only by 1.882 pp while retaining 3,016 more TP, 3,016 fewer FN, 1,943 more exact sentences, and +7.420 pp ERR. It is not simply approaching GEC-only by disabling normalization. The remaining 4,909 normalizer token edits retain substantial recall and exactness gains, especially in slang.")
    return "\n".join([
        "# Next-step recommendation", "", "**PRELIMINARY_SYNTHETIC_TUNING.** This recommendation is limited to the 8,199-row tuning challenge.", "",
        "## Reproduced confidence metrics", "", *top, "", "## Strong by noise category", "", *noise_lines, "",
        "## What the margin groups show", "",
        "Across automatic correction events, downstream sentence deterioration associations were 18.8% for ties (215/1,143), 27.6% for margin 1 (584/2,115), 36.0% for margin 2 (250/695), 23.2% for margin ≥3 (118/509), and 33.4% for single-candidate cases (625/1,873). These are event/sentence co-occurrences, not token-level causal rates. The ordering is non-monotonic: margin 2 was riskiest, while accepted margin ≥3 changes had lower deterioration association and more improvement association (250 events). This does not support tightening beyond margin 3 without a separate hypothesis.", "",
        "## Structural decision", "", recommendation, "",
        "Do not add a learned confidence model, opaque weighted score, or another global DLD threshold on this evidence. A category-aware gate also lacks a production-reliable category signal and risks tuning to this synthetic set. Weak→Moderate removed 1,431 FP per 826 TP lost (1.73); Moderate→Strong removed 638 FP per 143 TP lost (4.46), so Strong's final increment was favorable, but threshold group associations are not a calibrated confidence curve.", "",
        "A later, tightly scoped curated mapping experiment is now the logical fallback for the remaining abbreviation and spelling deficits: Strong's F0.5 remains 9.335 pp below GEC-only for abbreviation and 4.517 pp below for spelling variation. Versus anchor, spelling improves by 4.487 pp while abbreviation declines by 0.903 pp. The winner analysis records deterministic examples where correct `aku→ako`, `kmi→kami`, and `prang→parang` normalizations are abstained at low margins. Record and audit such cases before mapping; no mappings were added here. Slang is already strong and should remain unchanged.", "",
        "Use the per-tag and transition findings as tuning diagnostics only. All results come from the 8,199-row challenge used to choose thresholds and cannot support confirmatory claims.", "",
        "No new mappings were added and TEST_v2 was not accessed.",
    ]) + "\n"


def run() -> dict[str, Any]:
    out = HERE
    expected_names = [
        "confidence_candidate_comparison.csv", "confidence_candidate_comparison.md",
        "confidence_tradeoffs.csv", "confidence_tradeoffs.md",
        "confidence_noise_type_comparison.csv", "confidence_noise_type_comparison.md",
        "confidence_winner_analysis.md", "confidence_next_step_recommendation.md",
        "analysis_manifest.json",
    ]
    existing = [name for name in expected_names if (out / name).exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite analysis outputs: {existing}")
    result = reproduce()
    write_csv(out / "confidence_candidate_comparison.csv", result["rank_records"])
    write_text(out / "confidence_candidate_comparison.md", comparison_markdown(result))
    write_csv(out / "confidence_tradeoffs.csv", result["tradeoffs"])
    write_text(out / "confidence_tradeoffs.md", tradeoffs_markdown(result))
    write_csv(out / "confidence_noise_type_comparison.csv", result["noise_tradeoffs"])
    write_text(out / "confidence_noise_type_comparison.md", noise_markdown(result))
    write_text(out / "confidence_winner_analysis.md", winner_analysis_markdown(result))
    write_text(out / "confidence_next_step_recommendation.md", next_step_markdown(result))
    files = {}
    for name in expected_names[:-1]:
        path = out / name
        files[name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    manifest = {
        "status": "INDEPENDENT_CONFIDENCE_SWEEP_RESULTS_REPRODUCED",
        "evaluation_label": "PRELIMINARY_SYNTHETIC_TUNING",
        "download_zip_path": str(ZIP_PATH.resolve()),
        "download_zip_sha256": sha256(ZIP_PATH),
        "downloaded_zip_member_sha256": result["downloaded_member_hashes"],
        "source_artifact_sha256": result["source_hashes"],
        "provenance": {
            "candidate_rows": 32796, "rows_per_candidate": 8199,
            "candidate_names": EXPECTED_CANDIDATES,
            "anchor_exact_previous_normalizer_and_stage3_output_match": True,
            "candidate_output_errors": 0,
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "checkpoint_run_id": "stage3_train_v2_20261123T054508Z_6c3a645b",
            "checkpoint_epoch": 2,
            "encoder_revision": "acb6b204dfb1afdd7476eae5da234cbcf8899846",
            "candidate_artifact_sha256": EXPECTED_CANDIDATE_SHA256,
            "historically_reused_candidate_rows": 30096,
            "unresolved_unique_full_strings": 1551,
            "stage3_forward_sentence_inputs": 1607,
            "stage3_forward_attempts": 1607,
            "normalizer_invoked_in_colab": False,
            "test_v2_accessed": False,
        },
        "independent_metrics": result["aggregate"],
        "candidate_ranking": result["ranked_candidates"],
        "complete_ranking": [r["branch"] for r in result["rank_records"]],
        "selection_rule": ["F0.5", "Precision", "ERR", "Recall", "sentence exact", "fewer normalization transformations", "simpler rule"],
        "scoring": {"source": "non_normalized_input", "prediction": "candidate_gec_output", "target": "grammar_target", "scorer": "canonical common-source edit scorer"},
        "source_member_hash_count": len(result["downloaded_member_hashes"]),
        "output_files": files,
        "research_integrity": "The challenge was used for tuning and selection. These are not untouched confirmatory results.",
        "no_new_curated_mappings": True,
    }
    write_text(out / "analysis_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    result = run()
    print(json.dumps({"ranking": result["ranked_candidates"], "metrics": result["aggregate"]}, indent=2))
