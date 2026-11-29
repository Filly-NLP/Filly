#!/usr/bin/env python3
"""Rebuild the five FILLY defense figures from immutable scored CSV outputs."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCORES = ROOT / "score_outputs"
INPUT_SHA256 = "0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35"
NOISE_ORDER = ["ABBREVIATION", "SLANG", "SPELLING_VARIATION"]
STRATA = {
    "Pooled combined": "POOLED_COMBINED",
    "Manual extension": "FILLY_MANUAL_GEC_POSITIVE_EXTENSION",
    "Synthetic tuning": "PRELIMINARY_SYNTHETIC_TUNING",
}
COLORS = {"NORM": "#2878B5", "RAW": "#E07A24"}
METRIC_COLORS = {"Precision": "#2878B5", "Recall": "#59A14F", "F0.5": "#8B6BB1", "ERR": "#E07A24"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(name: str) -> list[dict[str, str]]:
    with (SCORES / name).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def as_float(value: str) -> float | None:
    return None if value in ("", None) else float(value)


def as_int(value: str) -> int:
    return int(value)


def unique_rows(rows: list[dict[str, str]], key_fields: tuple[str, ...], file_name: str) -> list[dict[str, str]]:
    """Drop exact duplicate records only; fail rather than hide conflicting ones."""
    found: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        key = tuple(row[k] for k in key_fields)
        if key in found and found[key] != row:
            raise ValueError(f"Conflicting duplicate key in {file_name}: {key}")
        found[key] = row
    return list(found.values())


def percent_axis(ax, *, x_axis: bool = False) -> None:
    if x_axis:
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 5), labels=["0", "25", "50", "75", "100"])
        ax.set_xlabel("Score (%)")
    else:
        ax.set_ylim(0, 1)
        ax.set_yticks(np.linspace(0, 1, 5), labels=["0", "25", "50", "75", "100"])
        ax.set_ylabel("Score (%)")


def style_axes(ax) -> None:
    ax.grid(axis="x", color="#D9DEE7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAB3C2")
    ax.spines["bottom"].set_color("#AAB3C2")


def base_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 14,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": "#1E293B",
        "axes.labelcolor": "#334155",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })


def add_footer(fig, text: str) -> None:
    fig.text(0.02, 0.018, text, ha="left", va="bottom", fontsize=8, color="#475569", wrap=True)


def save_figure(fig, name: str, pdf: PdfPages) -> None:
    fig.savefig(HERE / f"{name}.png", dpi=300, bbox_inches="tight", metadata={"Software": "make_plots.py"})
    pdf.savefig(fig, bbox_inches="tight", metadata={"Creator": "FILLY make_plots.py"})
    plt.close(fig)


def metric_bar_labels(ax, rects, values, fmt="{:.1f}%", color="#263238") -> None:
    for rect, value in zip(rects, values):
        if value is None:
            continue
        ax.annotate(fmt.format(value * 100),
                    (rect.get_x() + rect.get_width() / 2, rect.get_y() + rect.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=9, color=color)


def fig01(overall: dict[str, dict[str, str]]) -> plt.Figure:
    metrics = ["precision", "recall", "f0_5", "err"]
    names = ["Precision", "Recall", "F0.5", "ERR"]
    x = np.arange(len(metrics))
    width = 0.34
    fig, ax = plt.subplots(figsize=(10.5, 5.7))
    for i, cond in enumerate(("NORM", "RAW")):
        vals = [float(overall[cond][m]) / (100 if m == "err" else 1) for m in metrics]
        rects = ax.bar(x + (i - 0.5) * width, vals, width, color=COLORS[cond], label=f"{cond} · n=9,099")
        metric_bar_labels(ax, rects, vals)
    percent_axis(ax)
    ax.set_xticks(x, names)
    fig.suptitle("End-to-end performance on the common-source evaluation set", x=0.055, y=0.975,
                 ha="left", fontsize=14, weight="bold")
    fig.text(0.055, 0.91, "Candidate D normalization + frozen Stage 3 · pooled manual + synthetic rows",
             ha="left", va="bottom", color="#475569", fontsize=10)
    style_axes(ax)
    ax.legend(frameon=False, ncols=2, loc="upper right")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.84, bottom=0.16)
    add_footer(fig, "ERR = 100 × (E_before − E_after) / E_before. All four metrics use a 0–100% scale. Pooled set: 8,199 synthetic tuning rows + 900 manual-extension rows; not held-out validation.")
    return fig


def fig02(noise_rows: dict[tuple[str, str], dict[str, str]]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    y = np.arange(len(NOISE_ORDER))
    height = 0.34
    for i, cond in enumerate(("NORM", "RAW")):
        vals = [float(noise_rows[(noise, cond)]["f0_5"]) for noise in NOISE_ORDER]
        rects = ax.barh(y + (i - 0.5) * height, vals, height, color=COLORS[cond], label=cond)
        for rect, value in zip(rects, vals):
            ax.text(max(0.015, value - 0.02), rect.get_y() + rect.get_height() / 2,
                    f"{value * 100:.1f}%", ha="right" if value > 0.12 else "left", va="center",
                    color="white" if value > 0.12 else "#1E293B", fontsize=9, weight="bold")
    ax.set_yticks(y, [f"{n.replace('_', ' ').title()}\n(n=3,033 per condition)" for n in NOISE_ORDER])
    ax.invert_yaxis()
    percent_axis(ax, x_axis=True)
    fig.suptitle("End-to-end F0.5 by input-noise stratum", x=0.055, y=0.975, ha="left", fontsize=14, weight="bold")
    fig.text(0.055, 0.91, "Candidate D normalization + frozen Stage 3 · micro edit scores · blue = NORM; orange = RAW",
             ha="left", va="bottom", color="#475569", fontsize=10)
    style_axes(ax)
    fig.subplots_adjust(left=0.24, right=0.98, top=0.84, bottom=0.17)
    add_footer(fig, "F0.5 = 1.25·TP / (1.25·TP + 0.25·FN + FP). Each noise stratum contains 3,033 rows in both conditions. These are pooled rows, not an independent test set.")
    return fig


def fig03(stratum_rows: dict[str, dict[str, dict[str, str]]]) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.8), sharex=True, sharey=True)
    metric_names = [("precision", "Precision"), ("recall", "Recall"), ("f0_5", "F0.5")]
    for ax, (title, group_key) in zip(axes, STRATA.items()):
        data = stratum_rows[group_key]
        support = int(data["NORM"]["support"])
        y = np.arange(len(metric_names))
        height = 0.32
        for i, cond in enumerate(("NORM", "RAW")):
            vals = [float(data[cond][metric]) for metric, _ in metric_names]
            rects = ax.barh(y + (i - 0.5) * height, vals, height, color=COLORS[cond], label=f"{cond} · n={support:,}")
            for rect, value in zip(rects, vals):
                text_x = min(value - 0.02, 0.96) if value >= 0.12 else value + 0.015
                ax.text(text_x, rect.get_y() + rect.get_height() / 2, f"{value * 100:.1f}%",
                        ha="right" if value >= 0.12 else "left", va="center",
                        color="white" if value >= 0.12 else "#1E293B", fontsize=8, weight="bold")
        ax.set_title(f"{title}\nN={support:,} rows", fontsize=11, weight="bold", pad=10)
        ax.set_yticks(y, [label for _, label in metric_names])
        ax.invert_yaxis()
        percent_axis(ax, x_axis=True)
        style_axes(ax)
    fig.suptitle("Performance by data stratum", x=0.04, y=0.975, ha="left", fontsize=15, weight="bold")
    fig.text(0.04, 0.92, "End-to-end edit metrics · same reference target for NORM and RAW · blue = NORM; orange = RAW", ha="left", color="#475569", fontsize=10)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.84, bottom=0.18, wspace=0.20)
    add_footer(fig, "Manual extension = FILLY_MANUAL_GEC_POSITIVE_EXTENSION (900); synthetic = PRELIMINARY_SYNTHETIC_TUNING (8,199); pooled = their 9,099-row union. The pooled score is not an independent sample; synthetic rows were used in Candidate D tuning.")
    return fig


def metric_group_figure(rows: list[dict[str, str]], dimension: str, title: str, subtitle: str,
                        filename: str, min_support: int, limit: int) -> plt.Figure:
    # Exact duplicate entries are discarded; conflicting records make the build fail.
    rows = unique_rows(rows, ("group", "condition", "dimension", "label"), filename)
    norm = [r for r in rows if r["condition"] == "NORM" and as_int(r["gold_support"]) >= min_support]
    norm.sort(key=lambda r: (-as_int(r["gold_support"]), r["label"]))
    selected = norm[:limit]
    if not selected:
        raise ValueError(f"No {dimension} rows meet minimum support {min_support}")
    labels = [r["label"] for r in selected]
    lookup = {(r["label"], r["condition"]): r for r in rows}
    paired: list[tuple[str, dict[str, str] | None, dict[str, str] | None]] = []
    for label in labels:
        paired.append((label, lookup.get((label, "NORM")), lookup.get((label, "RAW"))))

    height = 0.34
    fig_height = max(5.5, 0.46 * len(paired) + 2.0)
    fig = plt.figure(figsize=(13.5, fig_height))
    grid = fig.add_gridspec(1, 2, width_ratios=(5.8, 2.2), wspace=0.04)
    ax = fig.add_subplot(grid[0, 0])
    count_ax = fig.add_subplot(grid[0, 1], sharey=ax)
    y = np.arange(len(paired))
    for i, cond in enumerate(("NORM", "RAW")):
        vals = []
        for _, nr, rr in paired:
            row = nr if cond == "NORM" else rr
            vals.append(as_float(row["f0_5"]) if row else None)
        bars = []
        for yi, value in zip(y, vals):
            if value is None:
                bars.append(None)
                continue
            rect = ax.barh(yi + (i - 0.5) * height, value, height, color=COLORS[cond], label=cond if yi == 0 else None)[0]
            bars.append(rect)
            if value >= 0.12:
                ax.text(value - 0.018, rect.get_y() + rect.get_height()/2, f"{value * 100:.1f}%", ha="right", va="center", color="white", fontsize=8, weight="bold")
            else:
                ax.text(value + 0.014, rect.get_y() + rect.get_height()/2, f"{value * 100:.1f}%", ha="left", va="center", color="#1E293B", fontsize=8, weight="bold")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    percent_axis(ax, x_axis=True)
    ax.set_title(title, loc="left", weight="bold", pad=18)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, ha="left", va="bottom", color="#475569", fontsize=9)
    style_axes(ax)

    count_ax.set_xlim(0, 1)
    count_ax.set_xticks([])
    count_ax.tick_params(axis="y", left=False, labelleft=False)
    for spine in count_ax.spines.values():
        spine.set_visible(False)
    count_ax.grid(False)
    count_ax.text(0.08, 1.015, "NORM support", transform=count_ax.transAxes, ha="left", va="bottom", fontsize=9, weight="bold", color=COLORS["NORM"])
    count_ax.text(0.57, 1.015, "RAW support", transform=count_ax.transAxes, ha="left", va="bottom", fontsize=9, weight="bold", color=COLORS["RAW"])
    for yi, (_, nr, rr) in enumerate(paired):
        n_norm = as_int(nr["gold_support"]) if nr else 0
        n_raw = as_int(rr["gold_support"]) if rr else 0
        count_ax.text(0.08, yi, f"{n_norm:,}", ha="left", va="center", fontsize=9, color="#334155")
        count_ax.text(0.57, yi, f"{n_raw:,}", ha="left", va="center", fontsize=9, color="#334155")

    fig.subplots_adjust(left=0.16, right=0.98, top=0.84, bottom=0.16, wspace=0.02)
    add_footer(fig, "F0.5 uses aligned input-to-target operations; rows with unresolved alignment are excluded and counted in source metrics. Registered tags are grouped by base label; unregistered fallback labels are excluded. This high-support slice is descriptive, not a population-wide tag claim.")
    return fig


def main() -> None:
    base_style()
    evaluation_manifest = json.loads((SCORES / "evaluation_manifest.json").read_text(encoding="utf-8"))
    pinned_input = evaluation_manifest["inputs"]["inference_inputs"]["sha256"]
    if pinned_input != INPUT_SHA256:
        raise ValueError(f"Inference input hash changed: {pinned_input}")

    source_names = ["aggregate_metrics.csv", "per_family_metrics.csv", "per_tag_metrics.csv"]
    source_hashes = {name: sha256(SCORES / name) for name in source_names}
    for name, digest in source_hashes.items():
        expected = evaluation_manifest["output_hashes"].get(name)
        if expected and digest != expected:
            raise ValueError(f"Scored output hash mismatch for {name}: {digest} != {expected}")

    aggregate = read_csv("aggregate_metrics.csv")
    common = [r for r in aggregate if r["metric_scope"] == "COMMON_SOURCE_END_TO_END"]
    overall_rows = [r for r in common if r["stratum"] == "POOLED_COMBINED"]
    overall = {r["condition"]: r for r in overall_rows}
    if set(overall) != {"NORM", "RAW"} or any(int(r["support"]) != 9099 for r in overall.values()):
        raise ValueError("Pooled common-source rows do not match the expected NORM/RAW support contract")

    noise_rows = {
        (r["primary_noise_type"], r["condition"]): r
        for r in common if r["primary_noise_type"] in NOISE_ORDER and r["source_dataset_label"] == ""
    }
    if set(noise_rows) != {(n, c) for n in NOISE_ORDER for c in ("NORM", "RAW")}:
        raise ValueError("Missing pooled noise type rows")
    if any(int(r["support"]) != 3033 for r in noise_rows.values()):
        raise ValueError("Noise-type support differs from expected pooled support")

    stratum_rows: dict[str, dict[str, dict[str, str]]] = {}
    for display, source_label in STRATA.items():
        if source_label == "POOLED_COMBINED":
            candidates = [r for r in common if r["stratum"] == source_label]
        else:
            candidates = [r for r in common if r["source_dataset_label"] == source_label]
        conditions = {r["condition"]: r for r in candidates if not r["primary_noise_type"]}
        if set(conditions) != {"NORM", "RAW"}:
            raise ValueError(f"Missing condition rows for stratum {display}")
        stratum_rows[source_label] = conditions
    expected_supports = {"POOLED_COMBINED": 9099, "FILLY_MANUAL_GEC_POSITIVE_EXTENSION": 900, "PRELIMINARY_SYNTHETIC_TUNING": 8199}
    for key, conditions in stratum_rows.items():
        if any(int(r["support"]) != expected_supports[key] for r in conditions.values()):
            raise ValueError(f"Unexpected support in stratum {key}")

    fam_rows = [r for r in read_csv("per_family_metrics.csv") if r["group"] == "POOLED_COMBINED" and r["dimension"] == "family"]
    tag_rows = [r for r in read_csv("per_tag_metrics.csv") if r["group"] == "POOLED_COMBINED" and r["dimension"] == "tag"]

    figures: list[tuple[str, plt.Figure]] = [
        ("figure_01_normalized_vs_raw", fig01(overall)),
        ("figure_02_f05_by_noise", fig02(noise_rows)),
        ("figure_03_data_strata", fig03(stratum_rows)),
        ("figure_04_gec_family_f05", metric_group_figure(
            fam_rows, "family", "High-support registered GEC families · F0.5",
            "GEC-stage operation alignment · NORM-selected families with ≥100 aligned gold edits",
            "per_family_metrics.csv", 100, 10)),
        ("figure_05_registered_tag_f05", metric_group_figure(
            tag_rows, "tag", "High-support registered tag classes · F0.5",
            "GEC-stage operation alignment · top 10 NORM tag classes with ≥150 aligned gold edits",
            "per_tag_metrics.csv", 150, 10)),
    ]

    pdf_path = HERE / "all_figures.pdf"
    with PdfPages(pdf_path, metadata={"Title": "FILLY combined evaluation defense figures", "Author": "FILLY evaluation", "Subject": "Candidate D common-source evaluation"}) as pdf:
        for name, fig in figures:
            save_figure(fig, name, pdf)

    plot_hashes = {f"{name}.png": sha256(HERE / f"{name}.png") for name, _ in figures}
    plot_hashes[pdf_path.name] = sha256(pdf_path)
    manifest = {
        "candidate": "Candidate D",
        "scorer_manifest": "score_outputs/evaluation_manifest.json",
        "inference_input_sha256": pinned_input,
        "score_input_hashes": source_hashes,
        "plot_hashes": plot_hashes,
        "plotting": {"matplotlib": matplotlib.__version__, "numpy": np.__version__, "python": __import__("platform").python_version(), "dpi": 300},
        "definitions": {
            "F0.5": "1.25*TP/(1.25*TP + 0.25*FN + FP)",
            "ERR": "100*(E_before-E_after)/E_before",
            "common_source": "NORM and RAW are scored on the same non-normalized source cohort against their shared reference targets",
            "family_and_tag": "GEC-stage input-to-target operation alignment; canonical registered labels only for the tag figure; exact duplicate rows removed only after asserting identical values",
        },
        "support_contract": {"pooled": 9099, "manual_extension": 900, "synthetic_tuning": 8199, "each_pooled_noise_type": 3033},
        "limitations": [
            "Pooled rows combine 8,199 synthetic tuning examples and 900 manual-extension examples; they do not form an independent held-out test set.",
            "Synthetic examples were used during Candidate D tuning.",
            "Family and tag figures show GEC-stage alignment metrics, not end-to-end metrics.",
            "Registered-tag metrics exclude unregistered fallback labels; the per-tag table collapses any @ suffix to the registered base label.",
            "The figures are descriptive and make no causal or inferential claim.",
        ],
    }
    (HERE / "plot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"figures": list(plot_hashes), "input_sha256": pinned_input, "score_input_hashes": source_hashes, "output": str(HERE)}, indent=2))


if __name__ == "__main__":
    main()
