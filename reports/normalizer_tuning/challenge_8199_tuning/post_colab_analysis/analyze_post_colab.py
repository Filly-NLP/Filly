"""Build candidate, noise-type, and gold-tag exactness reports from validated outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
TUNING = ROOT / "reports/normalizer_tuning/challenge_8199_tuning"
OUT = TUNING / "post_colab_analysis"
RESULTS = TUNING / "colab_results_analysis/results"
BUNDLE = TUNING / "bundle_contents"
PREPARED = ROOT / "reports/mock_defense_colab_eval_20261119/input/normalizer_outputs.parquet"
CANDIDATES = TUNING / "candidate_normalizer_inputs.parquet"
CANDIDATE_MANIFEST = TUNING / "candidate_normalizer_manifest.json"
HISTORICAL = BUNDLE / "old_inference_outputs.parquet"
HISTORICAL_MANIFEST = BUNDLE / "old_inference_manifest.json"
INFERENCE = RESULTS / "candidate_gec_outputs.parquet"
INFERENCE_MANIFEST = RESULTS / "candidate_gec_inference_manifest.json"
COLAB_PIPELINE_METRICS = RESULTS / "candidate_pipeline_metrics.csv"
COLAB_NOISE_METRICS = RESULTS / "candidate_noise_type_metrics.csv"
COLAB_SELECTION = RESULTS / "candidate_selection.csv"
COLAB_SUMMARY = RESULTS / "normalizer_8199_tuning_summary.json"
ZIP = Path(r"C:\Users\admin\Downloads\results-20261123T160636Z-1-001.zip")
SCORER_PATH = BUNDLE / "common_source_scorer.py"
EDIT_METRICS = BUNDLE / "filly_gec/evaluation/edit_metrics.py"
TAG_ANALYZER_PATH = ROOT / "scripts/evaluation/analyze_mock_defense_per_tag.py"
LABEL = "PRELIMINARY_SYNTHETIC_TUNING"
N = 8199
CANDIDATES_ORDER = ["candidate_current", "candidate_short_lt3_ed1", "candidate_short_gate", "candidate_short_lt5_ed1"]
BRANCHES = ["GEC-only", "Old Norm", *CANDIDATES_ORDER]
NOISE = {"SLANG": "Slang", "ABBREVIATION": "Abbreviation", "SPELLING_VARIATION": "Spelling variation"}
EXPECTED = {
    "zip": "32d6792da9b6f1deaf15f9ece1d15bb1d8f842b63776b94b0e79a881bbeae76a",
    "candidates": "99a92c4a1199ed496cda7559c0e5f9adaaf2ac460cd576a9cf17d1bc26b147db",
    "candidate_manifest": "e7772ba61032f5f29f4796b33672284afef00ac2e184f615c7e2861e9d090ca5",
    "prepared": "29cfa780f3ae451ebc30181f2e1e116cea3d25780a857419094bc5a52f0aba3f",
    "historical": "1db04d7a21a4b745dcb19a94944d2a4efd91b64562347088cf08326f98be0c54",
    "historical_manifest": "f37812a04c513d08d28b91d828018ad400a304a7051c03e8e5d41a708dc6cfe4",
    "inference": "1ffbf51096560a36c79609bea65eac04bef8ed0719bd91b3421be438085bd42b",
    "checkpoint": "90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449",
    "scorer": "0359adb921904a355795702d9a2c74d8d7a1ca00582e644cd3bdb3982e46e8e4",
}


def module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sys_path_bundle = str(BUNDLE)
import sys
if sys_path_bundle not in sys.path:
    sys.path.insert(0, sys_path_bundle)
scorer = module_from_path("canonical_common_source_scorer", SCORER_PATH)
tag_tools = module_from_path("established_gold_tag_analyzer", TAG_ANALYZER_PATH)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, data: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in data for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(data)


def check_source_hashes() -> dict[str, str]:
    paths = {
        "download_zip": ZIP, "candidate_inputs": CANDIDATES, "candidate_manifest": CANDIDATE_MANIFEST,
        "prepared_challenge": PREPARED, "historical_inference": HISTORICAL,
        "historical_manifest": HISTORICAL_MANIFEST, "candidate_inference": INFERENCE,
        "candidate_inference_manifest": INFERENCE_MANIFEST, "canonical_scorer": SCORER_PATH,
        "pinned_edit_metrics": EDIT_METRICS, "tag_analyzer": TAG_ANALYZER_PATH,
        "downloaded_candidate_metrics": COLAB_PIPELINE_METRICS,
        "downloaded_noise_metrics": COLAB_NOISE_METRICS,
        "downloaded_candidate_selection": COLAB_SELECTION,
        "downloaded_tuning_summary": COLAB_SUMMARY,
    }
    actual = {key: sha256(path) for key, path in paths.items()}
    expected = {
        "download_zip": EXPECTED["zip"], "candidate_inputs": EXPECTED["candidates"],
        "candidate_manifest": EXPECTED["candidate_manifest"], "prepared_challenge": EXPECTED["prepared"],
        "historical_inference": EXPECTED["historical"], "historical_manifest": EXPECTED["historical_manifest"],
        "candidate_inference": EXPECTED["inference"], "pinned_edit_metrics": EXPECTED["scorer"],
    }
    for key, digest in expected.items():
        if actual[key] != digest:
            raise ValueError(f"{key} SHA-256 mismatch: expected {digest}, found {actual[key]}")
    manifest = json.loads(INFERENCE_MANIFEST.read_text(encoding="utf-8"))
    frozen_manifest = json.loads(CANDIDATE_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("checkpoint_sha256") != EXPECTED["checkpoint"] or manifest.get("evaluation_label") != LABEL:
        raise ValueError("inference checkpoint or evaluation label mismatch")
    if manifest.get("candidate_artifact_sha256") != EXPECTED["candidates"] or manifest.get("normalizer_invoked") is not False:
        raise ValueError("inference manifest does not reference the frozen inputs / normalizer-free Colab run")
    if frozen_manifest.get("candidate_order") != CANDIDATES_ORDER:
        raise ValueError("frozen candidate order differs from the expected four candidates")
    if len(rows(CANDIDATES)) != 4 * N or len(rows(PREPARED)) != N or len(rows(HISTORICAL)) != N:
        raise ValueError("prepared, historical, or frozen candidate row count mismatch")
    inference = rows(INFERENCE)
    if len(inference) != 4 * N:
        raise ValueError("downloaded inference output does not contain 32,796 rows")
    by_name: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in CANDIDATES_ORDER}
    prepared = {r["sample_id"]: r for r in rows(PREPARED)}
    frozen = {(r["candidate_name"], r["sample_id"]): r for r in rows(CANDIDATES)}
    for r in inference:
        name, sid = r["candidate_name"], r["sample_id"]
        if name not in by_name or sid in by_name[name] or sid not in prepared:
            raise ValueError(f"unexpected or duplicate output key {name}/{sid}")
        f, p = frozen.get((name, sid)), prepared[sid]
        if f is None:
            raise ValueError(f"no frozen input for {name}/{sid}")
        for field in ("non_normalized_input", "grammar_target", "primary_noise_type"):
            if r.get(field) != f.get(field) or r.get(field) != p.get(field):
                raise ValueError(f"source/target/noise alignment failed for {name}/{sid}: {field}")
        if r.get("candidate_normalizer_output") != f.get("candidate_normalizer_output"):
            raise ValueError(f"normalized candidate output differs from frozen artifact for {name}/{sid}")
        if r.get("candidate_gec_error") or not isinstance(r.get("candidate_gec_output"), str):
            raise ValueError(f"missing or failed final prediction for {name}/{sid}")
        if r.get("checkpoint_sha256") != EXPECTED["checkpoint"] or r.get("candidate_sha256") != EXPECTED["candidates"]:
            raise ValueError(f"row-level provenance mismatch for {name}/{sid}")
        if r.get("aligned_tag_analysis_supported") is not False:
            raise ValueError("artifact unexpectedly claims aligned-tag analysis; inspect before continuing")
        for gold_field in ("expected_gec_tags_json", "gold_gec_edits_json", "gec_edit_spans_json"):
            if r.get(gold_field) != f.get(gold_field) or r.get(gold_field) != p.get(gold_field):
                raise ValueError(f"frozen gold metadata mismatch for {name}/{sid} ({gold_field})")
        by_name[name][sid] = r
    if any(len(group) != N or group.keys() != prepared.keys() for group in by_name.values()):
        raise ValueError("candidate output IDs or support do not align with frozen challenge")
    tag_tools.validate_challenge_rows(list(prepared.values()), EXPECTED["prepared"])
    return actual


def metric_tables(canonical: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    records = {r["branch"]: r for r in csv_rows(canonical / "candidate_pipeline_metrics.csv")}
    rank = {r["candidate_name"]: int(r["rank"]) for r in csv_rows(canonical / "candidate_selection.csv")}
    candidate = []
    for name in BRANCHES:
        m = records[name]
        item: dict[str, Any] = {"evaluation_label": LABEL, "branch": name, "rank": rank.get(name), "support": int(m["support"])}
        for key in ("tp", "fp", "fn", "e_before", "e_after", "sentence_exact_count"):
            item[key] = int(m[key])
        for key in ("precision", "recall", "f0_5", "err", "sentence_exact_rate"):
            item[key] = float(m[key])
            item[f"{key}_percent"] = float(m[key]) if key == "err" else float(m[key]) * 100
        for base, slug in (("GEC-only", "gec_only"), ("Old Norm", "old_normalizer")):
            b = records[base]
            for key in ("tp", "fp", "fn"):
                item[f"delta_{key}_vs_{slug}"] = int(m[key]) - int(b[key])
            for key in ("precision", "recall", "f0_5", "err", "sentence_exact_rate"):
                item[f"delta_{key}_pp_vs_{slug}"] = (float(m[key]) - float(b[key])) * (1 if key == "err" else 100)
            item[f"delta_sentence_exact_count_vs_{slug}"] = int(m["sentence_exact_count"]) - int(b["sentence_exact_count"])
        item["matches_old_normalizer_aggregate_metrics_exactly"] = all(
            m[k] == records["Old Norm"][k] for k in ("tp", "fp", "fn", "e_before", "e_after", "precision", "recall", "f0_5", "err", "sentence_exact_count", "sentence_exact_rate")
        ) if name == "candidate_current" else None
        candidate.append(item)

    noise_raw = {(r["branch"], r["noise_type"]): r for r in csv_rows(canonical / "candidate_noise_type_metrics.csv")}
    noise = []
    for name in BRANCHES:
        for key, label in NOISE.items():
            m = noise_raw[(name, key)]
            item = {"evaluation_label": LABEL, "branch": name, "noise_type": label, "support": int(m["support"])}
            for k in ("tp", "fp", "fn", "e_before", "e_after", "sentence_exact_count"):
                item[k] = int(m[k])
            for k in ("precision", "recall", "f0_5", "err", "sentence_exact_rate"):
                item[k] = float(m[k])
                item[f"{k}_percent"] = float(m[k]) if k == "err" else 100 * float(m[k])
            for base, slug in (("GEC-only", "gec_only"), ("candidate_current", "candidate_current")):
                b = noise_raw[(base, key)]
                for k in ("tp", "fp", "fn"):
                    item[f"delta_{k}_vs_{slug}"] = int(m[k]) - int(b[k])
                for k in ("precision", "recall", "f0_5", "err", "sentence_exact_rate"):
                    item[f"delta_{k}_pp_vs_{slug}"] = (float(m[k]) - float(b[k])) * (1 if k == "err" else 100)
                item[f"delta_sentence_exact_count_vs_{slug}"] = int(m["sentence_exact_count"]) - int(b["sentence_exact_count"])
            noise.append(item)
    return candidate, noise, records


def reproduce_canonical(canonical: Path) -> None:
    """Re-score the downloaded rows locally, then match Colab's reported tables."""
    canonical.mkdir(parents=True, exist_ok=True)
    scorer.score(type("ScoreArgs", (), {
        "prepared": str(PREPARED),
        "old_inference": str(HISTORICAL),
        "old_manifest": str(HISTORICAL_MANIFEST),
        "candidate_outputs": str(INFERENCE),
        "expected_candidate_outputs_sha256": EXPECTED["inference"],
        "scorer_sha256": EXPECTED["scorer"],
        "checkpoint_sha256": EXPECTED["checkpoint"],
        "output_dir": str(canonical),
        "bootstrap_reps": 2000,
        "seed": 20261123,
    })())
    comparisons = (
        (COLAB_PIPELINE_METRICS, canonical / "candidate_pipeline_metrics.csv", ("branch",)),
        (COLAB_NOISE_METRICS, canonical / "candidate_noise_type_metrics.csv", ("branch", "noise_type")),
    )
    numeric_fields = ("support", "tp", "fp", "fn", "e_before", "e_after", "precision", "recall", "f0_5", "err", "sentence_exact_count", "sentence_exact_rate")
    for downloaded, local, keys in comparisons:
        colab_rows, local_rows = csv_rows(downloaded), csv_rows(local)
        colab = {tuple(row[key] for key in keys): row for row in colab_rows}
        reproduced = {tuple(row[key] for key in keys): row for row in local_rows}
        if colab.keys() != reproduced.keys():
            raise ValueError(f"downloaded {downloaded.name} branch/category keys differ from local reproduction")
        for key in colab:
            for field in numeric_fields:
                if float(colab[key][field]) != float(reproduced[key][field]):
                    raise ValueError(f"downloaded {downloaded.name} differs at {key}/{field}")
    downloaded_rank = [row["candidate_name"] for row in sorted(csv_rows(COLAB_SELECTION), key=lambda r: int(r["rank"]))]
    reproduced_rank = [row["candidate_name"] for row in sorted(csv_rows(canonical / "candidate_selection.csv"), key=lambda r: int(r["rank"]))]
    if downloaded_rank != reproduced_rank:
        raise ValueError("downloaded candidate rank order differs from local reproduction")
    downloaded_summary = json.loads(COLAB_SUMMARY.read_text(encoding="utf-8"))
    local_selection = json.loads((canonical / "candidate_selection.json").read_text(encoding="utf-8"))
    if downloaded_summary.get("selection_rule", {}).get("winner") != local_selection.get("winner"):
        raise ValueError("downloaded candidate winner differs from local reproduction")


def tradeoff_table(candidate: list[dict[str, Any]]) -> list[dict[str, Any]]:
    current = next(r for r in candidate if r["branch"] == "candidate_current")
    results = []
    for name in CANDIDATES_ORDER[1:]:
        c = next(r for r in candidate if r["branch"] == name)
        fp_removed, tp_lost = current["fp"] - c["fp"], current["tp"] - c["tp"]
        results.append({
            "evaluation_label": LABEL, "candidate": name, "reference": "candidate_current",
            "fp_removed": fp_removed, "tp_lost": tp_lost, "fn_added": c["fn"] - current["fn"],
            "fp_removed_per_tp_lost": fp_removed / tp_lost if tp_lost else None,
            "f0_5_gain_per_1000_fp_removed_pp": 100000 * (c["f0_5"] - current["f0_5"]) / fp_removed if fp_removed else None,
            "delta_f0_5_pp": 100 * (c["f0_5"] - current["f0_5"]),
            "delta_err_pp": c["err_percent"] - current["err_percent"],
            "delta_exact_count": c["sentence_exact_count"] - current["sentence_exact_count"],
            "delta_exact_pp": c["sentence_exact_rate_percent"] - current["sentence_exact_rate_percent"],
        })
    return results


def paired_tag_stats(grouped: dict[str, list[str]], exact: dict[str, dict[str, bool]]) -> list[dict[str, Any]]:
    comparisons = [(name, "GEC-only") for name in CANDIDATES_ORDER]
    comparisons += [(name, "candidate_current") for name in CANDIDATES_ORDER[1:]]
    all_stats = []
    for branch, reference in comparisons:
        family = []
        for tag, ids in sorted(grouped.items()):
            n = len(ids)
            if n < tag_tools.SUPPORT_MINIMUM:
                continue
            improved = sum(exact[branch][sid] and not exact[reference][sid] for sid in ids)
            regressed = sum(not exact[branch][sid] and exact[reference][sid] for sid in ids)
            exact_delta = 100 * (sum(exact[branch][sid] for sid in ids) - sum(exact[reference][sid] for sid in ids)) / n
            family.append({
                "evaluation_label": LABEL, "tag": tag, "support": n, "comparison": branch, "reference": reference,
                "candidate_only_exact": improved, "reference_only_exact": regressed,
                "ties_excluded": n - improved - regressed,
                "direction": "candidate_better" if improved > regressed else "reference_better" if regressed > improved else "tied",
                "effect_exact_rate_delta_pp": exact_delta,
                "test": "two-sided exact McNemar/binomial on discordant paired sentence-exact outcomes",
                "minimum_support": tag_tools.SUPPORT_MINIMUM,
                "raw_p_value": tag_tools._exact_pvalue(improved, regressed),
            })
        adjusted = tag_tools._holm([r["raw_p_value"] for r in family])
        for row, p_adj in zip(family, adjusted):
            row["holm_adjusted_p_value"] = p_adj
            row["holm_family"] = f"{branch}_vs_{reference}"
            row["alpha"] = tag_tools.ALPHA
            row["statistically_significant_after_holm"] = p_adj < tag_tools.ALPHA
        all_stats.extend(family)
    return all_stats


def tag_tables() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    challenge = {r["sample_id"]: r for r in rows(PREPARED)}
    hist = {r["sample_id"]: r for r in rows(HISTORICAL)}
    predictions = rows(INFERENCE)
    per_candidate: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in CANDIDATES_ORDER}
    for r in predictions:
        per_candidate[r["candidate_name"]][r["sample_id"]] = r
    exact: dict[str, dict[str, bool]] = {name: {} for name in BRANCHES}
    for sid, row in challenge.items():
        target = row["grammar_target"]
        exact["GEC-only"][sid] = hist[sid]["non_normalized_gec_output"] == target
        exact["Old Norm"][sid] = hist[sid]["normalized_gec_output"] == target
    for name, group in per_candidate.items():
        exact[name] = {sid: row["candidate_gec_output"] == challenge[sid]["grammar_target"] for sid, row in group.items()}
    grouped: dict[str, list[str]] = defaultdict(list)
    for sid, row in challenge.items():
        tags = tag_tools._json_tags(row.get(tag_tools.TAG_FIELD), sid)
        if not tags:
            raise ValueError(f"empty gold tag list for {sid}")
        for tag in set(tags):
            grouped[tag].append(sid)
    table = []
    winner = CANDIDATES_ORDER[-1]
    for tag, ids in sorted(grouped.items()):
        out: dict[str, Any] = {"evaluation_label": LABEL, "tag": tag, "support": len(ids), "support_tier": tag_tools._support_tier(len(ids)), "multi_tag_membership_overlaps": True}
        for branch in BRANCHES:
            key = branch.lower().replace("-", "_").replace(" ", "_")
            count = sum(exact[branch][sid] for sid in ids)
            out[f"{key}_exact_count"] = count
            out[f"{key}_exact_rate"] = count / len(ids)
            out[f"{key}_exact_rate_percent"] = 100 * count / len(ids)
        for base, slug in (("GEC-only", "gec_only"), ("candidate_current", "candidate_current")):
            base_key = base.lower().replace("-", "_").replace(" ", "_")
            win_key = winner
            out[f"winner_minus_{slug}_exact_count"] = out[f"{win_key}_exact_count"] - out[f"{base_key}_exact_count"]
            out[f"winner_minus_{slug}_exact_rate_pp"] = out[f"{win_key}_exact_rate_percent"] - out[f"{base_key}_exact_rate_percent"]
        table.append(out)
    return table, paired_tag_stats(grouped, exact)


def write_reports(output: Path, candidates: list[dict[str, Any]], noise: list[dict[str, Any]], trade: list[dict[str, Any]], tags: list[dict[str, Any]], stats: list[dict[str, Any]], hashes: dict[str, str]) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "candidate_comparison.csv", candidates)
    write_csv(output / "noise_type_comparison.csv", noise)
    write_csv(output / "fp_tp_tradeoff.csv", trade)
    write_csv(output / "per_tag_exact_comparison.csv", tags)
    write_csv(output / "per_tag_exact_comparison_stats.csv", stats)

    lines = ["# Candidate comparison", "", f"**{LABEL}.** This 8,199-row synthetic set selected the candidate and is tuning evidence, not untouched confirmation. TEST_v2 was not accessed.", "", "All branches use `non_normalized_input` as the source and `grammar_target` as the target; candidate normalized outputs are only GEC inputs. `Old Norm` labels the historical old/current normalizer -> GEC baseline.", "", "Candidate ranks use the frozen rule: aggregate F0.5 first, then precision, ERR, recall, sentence exactness, fewer normalizer edits, and simpler configuration/name.", "", "| Branch | Rank | TP | FP | FN | Precision | Recall | F0.5 | ERR | Exact | Delta F0.5 vs GEC-only | Delta F0.5 vs old normalizer |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in candidates:
        lines.append(f"| {r['branch']} | {r['rank'] or '-'} | {r['tp']:,} | {r['fp']:,} | {r['fn']:,} | {r['precision_percent']:.2f}% | {r['recall_percent']:.2f}% | {r['f0_5_percent']:.2f}% | {r['err_percent']:.2f}% | {r['sentence_exact_count']:,}/{r['support']:,} ({r['sentence_exact_rate_percent']:.2f}%) | {r['delta_f0_5_pp_vs_gec_only']:+.2f} pp | {r['delta_f0_5_pp_vs_old_normalizer']:+.2f} pp |")
    cur = next(r for r in candidates if r["branch"] == "candidate_current")
    lines += ["", f"`candidate_current` reproduces Old Norm aggregate metrics exactly: **{cur['matches_old_normalizer_aggregate_metrics_exactly']}**. Its final output strings also match Old Norm row by row for all {N:,} examples.", "", "Every row in candidate_comparison.csv includes count deltas and percentage point deltas for precision, recall, F0.5, ERR, and exact rate against both baselines.", "", "## FP/TP tradeoff against candidate_current", "", "| Candidate | FP removed | TP lost | FN added | FP removed / TP lost | F0.5 gain per 1,000 FP removed (pp) | Delta ERR (pp) | Delta exact (pp) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in trade:
        lines.append(f"| {r['candidate']} | {r['fp_removed']:,} | {r['tp_lost']:,} | {r['fn_added']:,} | {r['fp_removed_per_tp_lost']:.3f} | {r['f0_5_gain_per_1000_fp_removed_pp']:+.3f} | {r['delta_err_pp']:+.2f} | {r['delta_exact_pp']:+.2f} |")
    (output / "candidate_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = ["# Noise type comparison", "", f"**{LABEL}.** Every noise type has support 2,733. Metrics use the same common source and target for all branches.", "", "| Branch | Noise type | TP | FP | FN | Precision | Recall | F0.5 | ERR | Exact | Delta F0.5 vs GEC | Delta F0.5 vs current |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in noise:
        lines.append(f"| {r['branch']} | {r['noise_type']} | {r['tp']:,} | {r['fp']:,} | {r['fn']:,} | {r['precision_percent']:.2f}% | {r['recall_percent']:.2f}% | {r['f0_5_percent']:.2f}% | {r['err_percent']:.2f}% | {r['sentence_exact_count']:,}/{r['support']:,} ({r['sentence_exact_rate_percent']:.2f}%) | {r['delta_f0_5_pp_vs_gec_only']:+.2f} pp | {r['delta_f0_5_pp_vs_candidate_current']:+.2f} pp |")
    (output / "noise_type_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    w = CANDIDATES_ORDER[-1]
    lines = ["# Gold tag incidence sentence exact comparison", "", f"**{LABEL}.** Rows are grouped by frozen gold-tag incidence. A multi-tag row appears once in each listed tag group, so support overlaps.", "", "The outcome is sentence exactness against `grammar_target`. Predicted aligned tag labels were not retained. This report does not claim token-level per-tag precision, recall, or F0.5.", "", "| Gold tag | Support | GEC-only exact | Current exact | Winner exact | Winner minus GEC-only | Winner minus current |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in tags:
        win = r[f"{w}_exact_rate_percent"]
        lines.append(f"| `{r['tag']}` | {r['support']} | {r['gec_only_exact_count']}/{r['support']} ({r['gec_only_exact_rate_percent']:.2f}%) | {r['candidate_current_exact_count']}/{r['support']} ({r['candidate_current_exact_rate_percent']:.2f}%) | {r[f'{w}_exact_count']}/{r['support']} ({win:.2f}%) | {r['winner_minus_gec_only_exact_rate_pp']:+.2f} pp | {r['winner_minus_candidate_current_exact_rate_pp']:+.2f} pp |")
    eligible = sum(r["support"] >= tag_tools.SUPPORT_MINIMUM for r in tags)
    winner_stats = [r for r in stats if r["comparison"] == w]
    sig = [r for r in winner_stats if r["statistically_significant_after_holm"]]
    lines += ["", f"There are {len(tags)} tag groups; {eligible} meet support >={tag_tools.SUPPORT_MINIMUM}. Lower-support groups are descriptive only.", "", "## Paired exact comparisons", "", "Every candidate was compared with GEC-only; conservative candidates were also compared with candidate_current. Tests use discordant paired sentence-exact outcomes and exact two-sided McNemar/binomial p-values. Holm correction is applied across eligible tag groups separately for each candidate/reference family.", "", f"The winner has {sum(r['reference']=='GEC-only' for r in winner_stats)} tests versus GEC-only and {sum(r['reference']=='candidate_current' for r in winner_stats)} versus current; {len(sig)} comparisons are significant after Holm.", "", "Winner comparisons significant after Holm:"]
    lines += [f"- `{r['tag']}` vs {r['reference']}: candidate only {r['candidate_only_exact']}, reference only {r['reference_only_exact']}, delta {r['effect_exact_rate_delta_pp']:+.2f} pp, raw p={r['raw_p_value']:.4g}, Holm p={r['holm_adjusted_p_value']:.4g}." for r in sig] or ["- None."]
    lines += ["", "All candidate tag exact counts/rates are in `per_tag_exact_comparison.csv`; all paired results and adjusted p-values are in `per_tag_exact_comparison_stats.csv`.", ""]
    (output / "per_tag_exact_comparison.md").write_text("\n".join(lines), encoding="utf-8")

    source_hashes = dict(hashes)
    for name, path in {
        "local_candidate_pipeline_metrics": OUT / "canonical_reproduction/candidate_pipeline_metrics.csv",
        "local_candidate_noise_metrics": OUT / "canonical_reproduction/candidate_noise_type_metrics.csv",
        "local_candidate_selection": OUT / "canonical_reproduction/candidate_selection.csv",
        "local_candidate_bootstrap": OUT / "canonical_reproduction/tuning_bootstrap_results.json",
        "local_candidate_exact_stats": OUT / "canonical_reproduction/tuning_exact_stats.json",
    }.items():
        source_hashes[name] = sha256(path)
    outputs = [p for p in output.iterdir() if p.is_file() and p.name != "analysis_manifest.json"]
    with zipfile.ZipFile(ZIP) as archive:
        members = []
        for info in archive.infolist():
            member_hash = hashlib.sha256(archive.read(info.filename)).hexdigest()
            extracted = RESULTS / Path(info.filename).name
            if not extracted.is_file() or sha256(extracted) != member_hash:
                raise ValueError(f"extracted ZIP member does not match archive content: {info.filename}")
            members.append({"path": info.filename, "bytes": info.file_size,
                            "sha256": member_hash, "extracted_path": str(extracted)})
    manifest = {
        "status": "NORMALIZER_8199_POST_COLAB_ANALYSIS_READY",
        "evaluation_label": LABEL,
        "provenance_validation": "PASSED",
        "analysis_scope": "preliminary synthetic tuning; not untouched final evaluation",
        "test_v2_accessed": False,
        "candidate_order": CANDIDATES_ORDER,
        "candidate_support": N,
        "total_candidate_rows": N * len(CANDIDATES_ORDER),
        "tag_method": "gold-tag incidence sentence exactness; multi-tag support overlaps; exact McNemar at support>=30; Holm within each pair family",
        "tag_metric_limit": "no token-level per-tag P/R/F0.5; aligned predicted tag labels were not retained",
        "scoring": "canonical common_source_scorer.py with pinned final_output_edit_counts scorer, source non_normalized_input, target grammar_target",
        "canonical_reproduction_matches_downloaded_metrics_noise_and_selection": True,
        "reproduction_command": "python reports/normalizer_tuning/challenge_8199_tuning/post_colab_analysis/analyze_post_colab.py",
        "source_artifact_sha256": source_hashes,
        "download_zip_path": str(ZIP),
        "download_zip_bytes": ZIP.stat().st_size,
        "download_zip_members": members,
        "output_artifact_sha256": {path.name: sha256(path) for path in outputs},
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def run(output: Path = OUT, reproduce: bool = True) -> dict[str, Any]:
    hashes = check_source_hashes()
    canonical = output / "canonical_reproduction"
    if reproduce:
        reproduce_canonical(canonical)
    candidate, noise, _ = metric_tables(canonical)
    # Verify candidate_current reproduces both historical counts and floating metrics.
    current = next(r for r in candidate if r["branch"] == "candidate_current")
    if current["matches_old_normalizer_aggregate_metrics_exactly"] is not True:
        raise ValueError("candidate_current does not reproduce Old Norm pipeline metrics")
    hist = {r["sample_id"]: r for r in rows(HISTORICAL)}
    outputs = rows(INFERENCE)
    current_outputs = {r["sample_id"]: r["candidate_gec_output"] for r in outputs if r["candidate_name"] == "candidate_current"}
    if any(current_outputs[sid] != r["normalized_gec_output"] for sid, r in hist.items()):
        raise ValueError("candidate_current final predictions differ from historical Old Norm")
    trade = tradeoff_table(candidate)
    tags, stats = tag_tables()
    return write_reports(output, candidate, noise, trade, tags, stats, hashes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--reuse-canonical", action="store_true", help="reuse previously validated canonical reproduction outputs")
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir, reproduce=not args.reuse_canonical), indent=2))


if __name__ == "__main__":
    main()
