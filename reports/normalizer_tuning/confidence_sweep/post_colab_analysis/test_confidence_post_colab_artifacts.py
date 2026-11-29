"""Focused checks for independently reproduced confidence-sweep tables."""
from __future__ import annotations

import csv
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read_csv(name):
    with (HERE / name).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_complete_ranking_and_anchor_reproduction():
    rows = read_csv("confidence_candidate_comparison.csv")
    assert len(rows) == 6
    assert rows[0]["branch"] == "candidate_confidence_strong"
    by_branch = {row["branch"]: row for row in rows}
    anchor = by_branch["candidate_anchor_short_lt5_ed1"]
    assert (int(anchor["support"]), int(anchor["tp"]), int(anchor["fp"]), int(anchor["fn"])) == (8199, 10951, 5380, 5558)
    assert int(anchor["e_before"]) == 16509
    assert int(anchor["e_after"]) == 9688
    assert int(anchor["sentence_exact_count"]) == 2366
    assert abs(float(anchor["f0_5"]) - 0.6691065951388805) < 1e-12
    assert (int(by_branch["GEC-only"]["tp"]), int(by_branch["GEC-only"]["fp"]), int(by_branch["GEC-only"]["fn"])) == (6389, 832, 10120)
    assert (int(by_branch["Old Norm"]["tp"]), int(by_branch["Old Norm"]["fp"]), int(by_branch["Old Norm"]["fn"])) == (11615, 7705, 4894)


def test_tradeoff_rows_recompute_fp_tp_counts_and_marginal_ratios():
    comparison = {row["branch"]: row for row in read_csv("confidence_candidate_comparison.csv")}
    trades = read_csv("confidence_tradeoffs.csv")
    assert len(trades) == 5
    for row in trades:
        candidate = comparison[row["candidate_name"]]
        baseline = comparison[row["baseline_name"]]
        assert int(row["fp_removed"]) == int(baseline["fp"]) - int(candidate["fp"])
        assert int(row["tp_lost"]) == int(baseline["tp"]) - int(candidate["tp"])
        assert int(row["fn_added"]) == int(candidate["fn"]) - int(baseline["fn"])
        if int(row["tp_lost"]) > 0:
            assert abs(float(row["fp_removed_per_tp_lost"]) - int(row["fp_removed"]) / int(row["tp_lost"])) < 1e-12
    strong = next(row for row in trades if row["candidate_name"] == "candidate_confidence_strong" and row["baseline_name"] == "candidate_confidence_moderate")
    assert (int(strong["fp_removed"]), int(strong["tp_lost"])) == (638, 143)
    assert abs(float(strong["fp_removed_per_tp_lost"]) - 638 / 143) < 1e-12


def test_noise_groups_cover_all_branches_and_frozen_support():
    rows = read_csv("confidence_noise_type_comparison.csv")
    assert len(rows) == 18
    groups = {(row["branch"], row["noise_type"]): row for row in rows}
    branches = {row["branch"] for row in rows}
    assert len(branches) == 6
    for branch in branches:
        for noise in ("SLANG", "ABBREVIATION", "SPELLING_VARIATION"):
            row = groups[(branch, noise)]
            assert int(row["support"]) == 2733
            assert int(row["tp"]) + int(row["fn"]) > 0
            assert abs(float(row["f0_5_delta_vs_anchor"]) - (
                float(row["f0_5"]) - float(groups[("candidate_anchor_short_lt5_ed1", noise)]["f0_5"])
            )) < 1e-12

