"""Common-source scoring and tuning-set diagnostics for frozen candidate runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from filly_gec.evaluation.edit_metrics import _final_output_edit_sets, _prf, final_output_edit_counts

LABEL = "PRELIMINARY_SYNTHETIC_TUNING"
ROWS = 8199
CATEGORIES = ("SLANG", "ABBREVIATION", "SPELLING_VARIATION")
SOURCE_FIELD = "non_normalized_input"
TARGET_FIELD = "grammar_target"
OLD_INFERENCE_SHA256 = "1db04d7a21a4b745dcb19a94944d2a4efd91b64562347088cf08326f98be0c54"
OLD_MANIFEST_SHA256 = "f37812a04c513d08d28b91d828018ad400a304a7051c03e8e5d41a708dc6cfe4"
CANONICAL_SCORER_SHA256 = "0359adb921904a355795702d9a2c74d8d7a1ca00582e644cd3bdb3982e46e8e4"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read(path: Path):
    return pq.read_table(path).to_pylist()


def _metric_counts(rows):
    sums = {key: sum(int(r[key]) for r in rows) for key in ("tp", "fp", "fn", "e_before", "e_after")}
    p = _prf(sums["tp"], sums["fp"], sums["fn"], beta=0.5)
    exact = sum(int(r["exact"]) for r in rows)
    n = len(rows)
    return {
        "support": n, **sums, "precision": float(p["precision"]), "recall": float(p["recall"]),
        "f0_5": float(p["f0_5"]), "err": (sums["e_before"] - sums["e_after"]) / sums["e_before"] * 100 if sums["e_before"] else None,
        "sentence_exact_count": exact, "sentence_exact_rate": exact / n if n else None,
    }


def _config_complexity(candidate_rows):
    explicit = candidate_rows.get("candidate_complexity")
    if isinstance(explicit, int) and not isinstance(explicit, bool) and explicit >= 0:
        return explicit
    raw = candidate_rows.get("candidate_config_json")
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, json.JSONDecodeError):
        parsed = {}
    return len(parsed) if isinstance(parsed, dict) else 1


def rank_candidates(candidate_metrics, candidate_rows, transformation_counts):
    """Apply the frozen aggregate-F0.5 selection and tie-breaker order."""
    return sorted(candidate_metrics, key=lambda name: (
        -candidate_metrics[name]["f0_5"],
        -candidate_metrics[name]["precision"],
        -(candidate_metrics[name]["err"] if candidate_metrics[name]["err"] is not None else -math.inf),
        -candidate_metrics[name]["recall"],
        -candidate_metrics[name]["sentence_exact_rate"],
        transformation_counts[name],
        _config_complexity(candidate_rows[name]),
        name,
    ))


def group_noise_type_metrics(branches, categories=CATEGORIES):
    """Aggregate every branch over the three frozen primary noise groups."""
    records = []
    for branch, rows in branches.items():
        for category in categories:
            selected = [row for row in rows.values() if row["primary_noise_type"] == category]
            if selected:
                records.append({"evaluation_label": LABEL, "branch": branch, "noise_type": category,
                                "scope": "COMMON_SOURCE_END_TO_END", **_metric_counts(selected)})
    return records


def confidence_tradeoffs_vs_anchor(aggregate, noise_records, anchor="candidate_anchor_short_lt5_ed1"):
    """Report count and metric deltas for every confidence candidate against the frozen anchor."""
    if anchor not in aggregate:
        raise ValueError(f"required confidence anchor is missing: {anchor}")
    fields = ("precision", "recall", "f0_5", "err", "sentence_exact_rate")
    rows = []
    for name, metrics in aggregate.items():
        if name in ("GEC-only", "Old Norm", anchor):
            continue
        baseline = aggregate[anchor]
        fp_removed = baseline["fp"] - metrics["fp"]
        tp_lost = baseline["tp"] - metrics["tp"]
        row = {
            "evaluation_label": LABEL,
            "candidate_name": name,
            "anchor_name": anchor,
            "fp_removed": fp_removed,
            "tp_lost": tp_lost,
            "fn_added": metrics["fn"] - baseline["fn"],
            "fp_removed_per_tp_lost": fp_removed / tp_lost if tp_lost > 0 else None,
        }
        row.update({f"{field}_delta": metrics[field] - baseline[field] for field in fields})
        rows.append(row)
    noise_tradeoffs = []
    by_branch_noise = {(row["branch"], row["noise_type"]): row for row in noise_records}
    for name in aggregate:
        if name in ("GEC-only", "Old Norm", anchor):
            continue
        for category in CATEGORIES:
            baseline = by_branch_noise.get((anchor, category))
            metrics = by_branch_noise.get((name, category))
            if baseline is None or metrics is None:
                continue
            fp_removed = baseline["fp"] - metrics["fp"]
            tp_lost = baseline["tp"] - metrics["tp"]
            row = {
                "evaluation_label": LABEL, "candidate_name": name,
                "anchor_name": anchor, "noise_type": category,
                "fp_removed": fp_removed, "tp_lost": tp_lost,
                "fn_added": metrics["fn"] - baseline["fn"],
                "fp_removed_per_tp_lost": fp_removed / tp_lost if tp_lost > 0 else None,
            }
            row.update({f"{field}_delta": metrics[field] - baseline[field] for field in fields})
            noise_tradeoffs.append(row)
    return rows, noise_tradeoffs


def _score_one(source: str, target: str, prediction: str):
    result = final_output_edit_counts(source, target, prediction)
    e_after = sum(_final_output_edit_sets(prediction, target).values())
    return {"tp": int(result["tp"]), "fp": int(result["fp"]), "fn": int(result["fn"]),
            "e_before": int(result["gold_edit_count"]), "e_after": int(e_after), "exact": prediction == target}


def _validate_rows(prepared, old_rows, candidate_rows):
    if len(prepared) != ROWS or len(old_rows) != ROWS:
        raise ValueError("expected 8,199 challenge and historical inference rows")
    base = {row["sample_id"]: row for row in prepared}
    old = {row["sample_id"]: row for row in old_rows}
    if len(base) != ROWS or len(old) != ROWS or base.keys() != old.keys():
        raise ValueError("historical baseline IDs do not align with frozen challenge")
    candidates = {}
    for row in candidate_rows:
        name, sample_id = row.get("candidate_name"), row.get("sample_id")
        if not isinstance(name, str) or sample_id not in base:
            raise ValueError("candidate output has missing candidate or unknown sample ID")
        if not isinstance(row.get("candidate_gec_output"), str) or row.get("candidate_gec_error"):
            raise ValueError(f"candidate inference failed for {name}/{sample_id}")
        source = base[sample_id]
        for field in ("non_normalized_input", "grammar_target", "primary_noise_type"):
            if row.get(field) != source.get(field):
                raise ValueError(f"candidate output changed common {field} at {name}/{sample_id}")
        if row.get("candidate_normalizer_output") is None:
            raise ValueError("candidate provenance lost candidate_normalizer_output")
        candidates.setdefault(name, {})[sample_id] = row
    for name, group in candidates.items():
        if len(group) != ROWS or group.keys() != base.keys():
            raise ValueError(f"candidate {name} lacks the complete frozen ID set")
    return base, old, candidates


def _branch_rows(prepared_by_id, old_by_id, candidate_by_name):
    branches = {"GEC-only": {}, "Old Norm": {}}
    names = list(candidate_by_name)
    for name in names:
        branches[name] = {}
    for sample_id, challenge in prepared_by_id.items():
        source, target = challenge[SOURCE_FIELD], challenge[TARGET_FIELD]
        historical = old_by_id[sample_id]
        if historical.get(SOURCE_FIELD) != source or historical.get(TARGET_FIELD) != target:
            raise ValueError(f"historical baseline changed common source or target at {sample_id}")
        for field in ("non_normalized_gec_output", "normalized_gec_output"):
            if not isinstance(historical.get(field), str):
                raise ValueError(f"historical baseline missing {field}")
        branches["GEC-only"][sample_id] = {
            **_score_one(source, target, historical["non_normalized_gec_output"]),
            "prediction": historical["non_normalized_gec_output"], "primary_noise_type": challenge["primary_noise_type"],
        }
        branches["Old Norm"][sample_id] = {
            **_score_one(source, target, historical["normalized_gec_output"]),
            "prediction": historical["normalized_gec_output"], "primary_noise_type": challenge["primary_noise_type"],
        }
        for name in names:
            row = candidate_by_name[name][sample_id]
            normalizer_edits = sum(_final_output_edit_sets(source, row["candidate_normalizer_output"]).values())
            branches[name][sample_id] = {
                **_score_one(source, target, row["candidate_gec_output"]),
                "prediction": row["candidate_gec_output"], "primary_noise_type": challenge["primary_noise_type"],
                "normalizer_edit_count": normalizer_edits,
            }
    return branches


def exact_mcnemar(first: list[dict], second: list[dict]):
    first_only = second_only = both = neither = 0
    for a, b in zip(first, second):
        ax, bx = bool(a["exact"]), bool(b["exact"])
        if ax and bx: both += 1
        elif ax: first_only += 1
        elif bx: second_only += 1
        else: neither += 1
    discordant = first_only + second_only
    if discordant == 0:
        p = "1.00000000E+00"
    else:
        tail = min(first_only, second_only)
        numerator = 2 * sum(math.comb(discordant, k) for k in range(tail + 1))
        with localcontext() as ctx:
            ctx.prec = max(1000, discordant + 10)
            probability = min(Decimal(1), Decimal(numerator) / Decimal(1 << discordant))
            p = "1.00000000E+00" if probability == 1 else f"{probability:.8E}"
    return {"first_only_exact": first_only, "second_only_exact": second_only,
            "both_exact": both, "neither_exact": neither, "discordant_pairs": discordant,
            "exact_mcnemar_p_two_sided": p}


def paired_bootstrap(first_rows: list[dict], second_rows: list[dict], reps: int = 2000, seed: int = 20261123):
    if reps < 100:
        raise ValueError("bootstrap reps must be >= 100")
    if len(first_rows) != len(second_rows) or len(first_rows) != ROWS:
        raise ValueError("paired bootstrap inputs must have 8,199 aligned rows")
    groups = {cat: [i for i, r in enumerate(first_rows) if r["primary_noise_type"] == cat] for cat in CATEGORIES}
    if any(not indices for indices in groups.values()) or sum(map(len, groups.values())) != ROWS:
        raise ValueError("unexpected or missing challenge noise category")
    metric_keys = ("precision", "recall", "f0_5", "err")
    count_keys = ("tp", "fp", "fn", "e_before", "e_after")
    matrices = []
    for rows in (first_rows, second_rows):
        matrices.append({cat: np.asarray([[r[k] for k in count_keys] for r in rows if r["primary_noise_type"] == cat], dtype=np.int64) for cat in CATEGORIES})
    rng = np.random.default_rng(seed)
    deltas = {key: np.empty(reps, dtype=np.float64) for key in metric_keys}
    for replicate in range(reps):
        totals = [np.zeros(len(count_keys), dtype=np.int64), np.zeros(len(count_keys), dtype=np.int64)]
        for cat in CATEGORIES:
            indexes = rng.integers(0, len(groups[cat]), size=len(groups[cat]))
            for branch in range(2):
                totals[branch] += matrices[branch][cat][indexes].sum(axis=0)
        stats = []
        for values in totals:
            p = _prf(int(values[0]), int(values[1]), int(values[2]), beta=0.5)
            stats.append({"precision": float(p["precision"]), "recall": float(p["recall"]), "f0_5": float(p["f0_5"]),
                          "err": (int(values[3]) - int(values[4])) / int(values[3]) * 100 if values[3] else 0.0})
        for key in metric_keys:
            deltas[key][replicate] = stats[0][key] - stats[1][key]
    return {key: {"low": float(np.percentile(vals, 2.5)), "high": float(np.percentile(vals, 97.5))} for key, vals in deltas.items()} | {
        "method": "paired category-stratified percentile bootstrap over sample IDs",
        "replicates": reps, "seed": seed, "delta_direction": "first branch minus second branch",
    }


def _metric_record(branch: str, result: dict):
    return {"evaluation_label": LABEL, "scope": "COMMON_SOURCE_END_TO_END", "branch": branch,
            "source_field": SOURCE_FIELD, "target_field": TARGET_FIELD, **result,
            "precision_percent": 100 * result["precision"], "recall_percent": 100 * result["recall"],
            "f0_5_percent": 100 * result["f0_5"], "err_percent": result["err"],
            "sentence_exact_rate_percent": 100 * result["sentence_exact_rate"]}


def _write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def score(args):
    prepared_path, old_path, old_manifest_path = map(Path, (args.prepared, args.old_inference, args.old_manifest))
    if sha256(old_path) != OLD_INFERENCE_SHA256 or sha256(old_manifest_path) != OLD_MANIFEST_SHA256:
        raise ValueError("historical artifact or manifest checksum mismatch")
    old_manifest = json.loads(old_manifest_path.read_text(encoding="utf-8"))
    if old_manifest.get("output_sha256") != OLD_INFERENCE_SHA256 or old_manifest.get("rows") != ROWS:
        raise ValueError("historical baseline manifest failed integrity validation")
    prepared = _read(prepared_path)
    old_rows = _read(old_path)
    candidate_rows = _read(Path(args.candidate_outputs))
    if sha256(Path(args.candidate_outputs)) != args.expected_candidate_outputs_sha256:
        raise ValueError("candidate GEC output SHA-256 differs from inference manifest")
    _, _, candidates = _validate_rows(prepared, old_rows, candidate_rows)
    branches = _branch_rows({r["sample_id"]: r for r in prepared}, {r["sample_id"]: r for r in old_rows}, candidates)
    aggregate = {name: _metric_counts(list(rows.values())) for name, rows in branches.items()}
    expected_baselines = {
        "GEC-only": (6389, 832, 10120),
        "Old Norm": (11615, 7705, 4894),
    }
    for name, expected in expected_baselines.items():
        actual = tuple(aggregate[name][field] for field in ("tp", "fp", "fn"))
        if actual != expected:
            raise ValueError(f"historical {name} baseline did not reproduce the validated common-source counts: {actual}")
    anchor_name = "candidate_anchor_short_lt5_ed1"
    if anchor_name in aggregate:
        anchor_counts = tuple(aggregate[anchor_name][field] for field in ("tp", "fp", "fn"))
        if anchor_counts != (10951, 5380, 5558) or abs(aggregate[anchor_name]["f0_5"] - 0.669106595) > 1e-8:
            raise ValueError(f"validated anchor common-source metrics failed reproduction: {anchor_counts}")
    if args.scorer_sha256 != CANONICAL_SCORER_SHA256:
        raise ValueError("common-source scoring must use the pinned canonical FILLY edit scorer")
    changes = {name: sum(int(row.get("normalizer_edit_count", 0)) for row in rows.values()) for name, rows in branches.items() if name not in ("GEC-only", "Old Norm")}
    config_rows = {name: rows[next(iter(rows))] for name, rows in candidates.items()}
    rank = rank_candidates({name: aggregate[name] for name in candidates}, config_rows, changes)
    winner = rank[0]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    metric_records = [_metric_record(name, result) for name, result in aggregate.items()]
    _write_csv(out / "candidate_pipeline_metrics.csv", metric_records)
    noise_records = group_noise_type_metrics(branches)
    _write_csv(out / "candidate_noise_type_metrics.csv", noise_records)
    tradeoff_records, noise_tradeoffs = confidence_tradeoffs_vs_anchor(aggregate, noise_records, anchor_name)
    _write_csv(out / "candidate_tradeoffs_vs_anchor.csv", tradeoff_records)
    _write_csv(out / "candidate_noise_tradeoffs_vs_anchor.csv", noise_tradeoffs)
    selection_rows = []
    for place, name in enumerate(rank, start=1):
        selection_rows.append({"rank": place, "candidate_name": name, "candidate_config_json": candidates[name][next(iter(candidates[name]))].get("candidate_config_json"),
                               "f0_5": aggregate[name]["f0_5"], "precision": aggregate[name]["precision"],
                               "err": aggregate[name]["err"], "recall": aggregate[name]["recall"],
                               "sentence_exact_rate": aggregate[name]["sentence_exact_rate"],
                               "normalizer_token_edit_count": changes[name], "candidate_complexity": _config_complexity(config_rows[name]),
                               "selection_rule": "F0.5, precision, ERR, recall, exact rate, fewer normalizer token edits, lower declared candidate complexity, candidate name"})
    _write_csv(out / "candidate_selection.csv", selection_rows)
    selection_json = {"evaluation_label": LABEL, "selection_rule_frozen_before_results": True,
                      "primary_metric": "highest aggregate common-source F0.5",
                      "tie_breakers": ["Precision", "ERR", "Recall", "Sentence Exact", "fewer normalizer token edits", "lower declared candidate_complexity", "candidate name"],
                      "winner": winner, "ranking": selection_rows,
                      "normalizer_transformations_for_tiebreak": "sum of canonical source-to-frozen-candidate token edit multiset counts"}
    (out / "candidate_selection.json").write_text(json.dumps(selection_json, indent=2), encoding="utf-8")

    winner_rows = list(branches[winner].values())
    diagnostic_comparisons = {}
    for baseline in ("Old Norm", "GEC-only"):
        baseline_rows = list(branches[baseline].values())
        diagnostic_comparisons[f"winner_vs_{baseline.lower().replace(' ', '_')}"] = {
            "paired_bootstrap": paired_bootstrap(winner_rows, baseline_rows, reps=args.bootstrap_reps, seed=args.seed),
            "exact_mcnemar": exact_mcnemar(winner_rows, baseline_rows),
        }
    (out / "tuning_bootstrap_results.json").write_text(json.dumps({"evaluation_label": "TUNING-SET DIAGNOSTICS", **{k: v["paired_bootstrap"] for k, v in diagnostic_comparisons.items()}}, indent=2), encoding="utf-8")
    (out / "tuning_exact_stats.json").write_text(json.dumps({"evaluation_label": "TUNING-SET DIAGNOSTICS", **{k: v["exact_mcnemar"] for k, v in diagnostic_comparisons.items()}}, indent=2), encoding="utf-8")

    def delta(a, b):
        fields = ("tp", "fp", "fn", "e_before", "e_after", "precision", "recall", "f0_5", "err", "sentence_exact_count", "sentence_exact_rate")
        return {key: aggregate[a][key] - aggregate[b][key] for key in fields}
    comparisons = {"winner_minus_gec_only": delta(winner, "GEC-only"), "winner_minus_old_normalizer": delta(winner, "Old Norm")}
    old_fp, new_fp = aggregate["Old Norm"]["fp"], aggregate[winner]["fp"]
    old_tp, new_tp = aggregate["Old Norm"]["tp"], aggregate[winner]["tp"]
    fp_removed = old_fp - new_fp
    tp_lost = old_tp - new_tp
    summary = {
        "status": "PRELIMINARY_SYNTHETIC_TUNING_SCORED", "evaluation_label": LABEL,
        "tuning_disclosure": "The 8,199-row synthetic challenge was used for candidate selection and optimization; results are tuning-set results, not untouched held-out test results.",
        "rows": ROWS, "candidate_count": len(candidates), "candidate_names": list(candidates),
        "source_field": SOURCE_FIELD, "target_field": TARGET_FIELD,
        "selection_rule": selection_json, "winner_metrics": aggregate[winner],
        "baseline_metrics": {"GEC-only": aggregate["GEC-only"], "Old Norm": aggregate["Old Norm"]},
        "all_metrics": aggregate, "winner_deltas": comparisons,
        "old_normalizer_fp": old_fp, "winner_fp": new_fp, "fp_absolute_reduction": fp_removed,
        "fp_percentage_reduction": (fp_removed / old_fp * 100) if old_fp else None,
        "old_normalizer_tp": old_tp, "winner_tp": new_tp,
        "tp_gained_or_lost": new_tp - old_tp,
        "fp_removed_per_tp_lost": (fp_removed / tp_lost) if tp_lost > 0 else None,
        "winner_f0_5_improved_over_old_normalizer": aggregate[winner]["f0_5"] > aggregate["Old Norm"]["f0_5"],
        "winner_f0_5_surpassed_gec_only": aggregate[winner]["f0_5"] > aggregate["GEC-only"]["f0_5"],
        "noise_type_metrics": noise_records,
        "confidence_tradeoffs_vs_anchor": tradeoff_records,
        "confidence_noise_tradeoffs_vs_anchor": noise_tradeoffs,
        "tuning_set_diagnostics": diagnostic_comparisons,
        "test_v2_accessed": False,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out / "normalizer_8199_tuning_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (out / "tuning_run_manifest.json").write_text(json.dumps({
        "status": summary["status"], "evaluation_label": LABEL, "rows": ROWS, "candidate_count": len(candidates),
        "candidate_outputs_sha256": args.expected_candidate_outputs_sha256,
        "old_inference_sha256": sha256(old_path), "old_inference_manifest_sha256": sha256(old_manifest_path),
        "prepared_challenge_sha256": sha256(prepared_path), "scorer_sha256": args.scorer_sha256,
        "winner": winner, "selection_rule": selection_json["tie_breakers"], "checkpoint_sha256": args.checkpoint_sha256,
        "test_v2_accessed": False, "completed_utc": summary["completed_utc"],
    }, indent=2), encoding="utf-8")
    (out / "normalizer_8199_tuning_summary.md").write_text(render_summary(summary), encoding="utf-8")
    print(json.dumps({"status": summary["status"], "winner": winner, "metrics": aggregate[winner], "output_dir": str(out)}, indent=2))
    return summary


def render_summary(summary):
    def row(name, stats):
        return f"| {name} | {stats['tp']} | {stats['fp']} | {stats['fn']} | {100*stats['precision']:.2f}% | {100*stats['recall']:.2f}% | {100*stats['f0_5']:.2f}% | {stats['err']:.2f}% | {stats['sentence_exact_count']}/{stats['support']} ({100*stats['sentence_exact_rate']:.2f}%) |"
    metrics = summary["all_metrics"]
    winner = summary["selection_rule"]["winner"]
    lines = ["# PRELIMINARY_SYNTHETIC_TUNING", "",
             "The 8,199-row synthetic challenge was used for candidate selection and optimization. These are tuning-set results, not untouched held-out test results. Final TEST_v2 was not accessed.", "",
             "## Common-source tuning comparison", "",
             "All branches use `source = non_normalized_input` and `target = grammar_target`.", "",
             "| Branch | TP | FP | FN | Precision | Recall | F0.5 | ERR | Exact |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, stats in metrics.items():
        lines.append(row(name, stats))
    for label, key in (("Winner minus GEC-only", "winner_minus_gec_only"), ("Winner minus Old Norm", "winner_minus_old_normalizer")):
        d = summary["winner_deltas"][key]
        lines += ["", f"{label}: TP {d['tp']:+}, FP {d['fp']:+}, FN {d['fn']:+}, Precision {100*d['precision']:+.2f} pp, Recall {100*d['recall']:+.2f} pp, F0.5 {100*d['f0_5']:+.2f} pp, ERR {d['err']:+.2f} pp, Exact {d['sentence_exact_count']:+} ({100*d['sentence_exact_rate']:+.2f} pp)."]
    lines += ["", "## Confidence candidate tradeoffs against anchor", "",
              "Positive FP removed and TP lost values mean fewer FP or TP than the anchor. Metric deltas are candidate minus anchor; all results remain tuning-set diagnostics.", "",
              "| Candidate | FP removed | TP lost | FN added | FP removed / TP lost | Precision | Recall | F0.5 | ERR | Exact rate |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for item in summary["confidence_tradeoffs_vs_anchor"]:
        ratio = "n/a" if item["fp_removed_per_tp_lost"] is None else f"{item['fp_removed_per_tp_lost']:.3f}"
        lines.append(f"| {item['candidate_name']} | {item['fp_removed']:+} | {item['tp_lost']:+} | {item['fn_added']:+} | {ratio} | {100*item['precision_delta']:+.3f} pp | {100*item['recall_delta']:+.3f} pp | {100*item['f0_5_delta']:+.3f} pp | {item['err_delta']:+.3f} pp | {100*item['sentence_exact_rate_delta']:+.3f} pp |")
    lines += ["", "## Confidence candidate tradeoffs by noise type", "",
              "| Candidate | Noise type | FP removed | TP lost | FN added | FP removed / TP lost | F0.5 delta | Precision delta |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for item in summary["confidence_noise_tradeoffs_vs_anchor"]:
        ratio = "n/a" if item["fp_removed_per_tp_lost"] is None else f"{item['fp_removed_per_tp_lost']:.3f}"
        lines.append(f"| {item['candidate_name']} | {item['noise_type']} | {item['fp_removed']:+} | {item['tp_lost']:+} | {item['fn_added']:+} | {ratio} | {100*item['f0_5_delta']:+.3f} pp | {100*item['precision_delta']:+.3f} pp |")
    lines += ["", "## Winner and false-positive tradeoff", "",
              f"Winner: `{winner}`.",
              f"F0.5 improved over old normalizer: {'YES' if summary['winner_f0_5_improved_over_old_normalizer'] else 'NO'}; surpassed GEC-only: {'YES' if summary['winner_f0_5_surpassed_gec_only'] else 'NO'}.",
              f"Old normalizer FP {summary['old_normalizer_fp']:,}; winner FP {summary['winner_fp']:,}; reduction {summary['fp_absolute_reduction']:,} ({summary['fp_percentage_reduction']:.2f}%).",
              f"Old normalizer TP {summary['old_normalizer_tp']:,}; winner TP {summary['winner_tp']:,}; change {summary['tp_gained_or_lost']:+,}.",
              f"FP removed per TP lost: {summary['fp_removed_per_tp_lost'] if summary['fp_removed_per_tp_lost'] is not None else 'not applicable'}.", "",
              "## Tuning-set diagnostics", "",
              "Paired bootstrap intervals and exact-match McNemar tests are tuning-set diagnostics because these rows selected the candidate.", "",
              "## Noise-type metrics", "",
              "| Branch | Noise type | TP | FP | FN | Precision | Recall | F0.5 | ERR | Exact |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for item in summary["noise_type_metrics"]:
        lines.append(f"| {item['branch']} | {item['noise_type']} | {item['tp']} | {item['fp']} | {item['fn']} | {100*item['precision']:.2f}% | {100*item['recall']:.2f}% | {100*item['f0_5']:.2f}% | {item['err']:.2f}% | {item['sentence_exact_count']}/{item['support']} ({100*item['sentence_exact_rate']:.2f}%) |")
    lines += ["", "Compare `candidate_noise_type_metrics.csv` for slang, abbreviation, and spelling variation across every candidate and historical baseline.", "",
              "## Final evaluation", "", "Freeze the winning normalizer and evaluate once on sealed TEST_v2 for independent final results."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--old-inference", required=True)
    parser.add_argument("--old-manifest", required=True)
    parser.add_argument("--candidate-outputs", required=True)
    parser.add_argument("--expected-candidate-outputs-sha256", required=True)
    parser.add_argument("--scorer-sha256", required=True)
    parser.add_argument("--checkpoint-sha256", default="90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261123)
    score(parser.parse_args())


if __name__ == "__main__":
    main()
