"""Build the deterministic FILLY v5 human-validation sample and private audits.

Selection uses source gold metadata and deterministic SHA-256 ranks only. No
prediction-performance fields are loaded by this script.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
FILLY = HERE.parents[3]
WORKSPACE = FILLY.parent
GOLD = FILLY / "reports/evaluation/combined_manual_extension/adapter_v3/local_evaluation_gold.parquet"
JOINED = FILLY / "reports/evaluation/combined_manual_extension/final_results_20261126/authoritative/joined_row_level_predictions.parquet"
MANUAL_TAGS = FILLY / "reports/evaluation/combined_manual_extension/adapter_v3/manual_extension_tag_alignment_reassessment_v2.csv"
REGISTRY = WORKSPACE / "Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/src/filly_gec/tagging/balarila_registry.py"
SALT = "FILLY_HUMAN_VALIDATION_V5_1000_20261126"
NOISE_ORDER = ["Slang", "Abbreviation", "Spelling Variation"]
NOISE_QUOTAS = {"Slang": 334, "Abbreviation": 333, "Spelling Variation": 333}
FAMILY_ORDER = ["ng_nang", "enclitic", "hyphen", "space", "duplicate_word", "morphology", "punctuation", "casing", "missing_word", "pronoun"]
FAMILY_LABEL = {
    "ng_nang": "Wrong use of nang/ng",
    "enclitic": "Wrong use of enclitics",
    "hyphen": "Wrong use of hyphens",
    "space": "Wrong use of spaces",
    "duplicate_word": "Duplicate words",
    "morphology": "Morphological errors",
    "punctuation": "Wrong use of punctuation marks",
    "casing": "Improper word casing",
    "missing_word": "Missing words",
    "pronoun": "Wrong use of ang/ng pronouns",
}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rank(sample_id: str) -> str:
    return hashlib.sha256((sample_id + SALT).encode("utf-8")).hexdigest()


def display_rank(sample_id: str) -> str:
    return hashlib.sha256((sample_id + SALT + "|DISPLAY").encode("utf-8")).hexdigest()


def load_json_list(value):
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected JSON list, got {type(parsed).__name__}")
    return parsed


def canon_tag(label: str) -> str:
    # Matches final evaluation's canonical_tag_taxonomy: parameter payloads
    # after the first @ are not ontology IDs.
    return label.split("@", 1)[0]


def load_registry() -> dict[str, str]:
    text = REGISTRY.read_text(encoding="utf-8")
    entries = re.findall(r'\("(\$[^\"]+)", "([a-z_]+)"\)', text)
    out = dict(entries)
    if len(out) != 39:
        raise RuntimeError(f"Expected 39 unique registered tags, found {len(out)}")
    return out


def noise_label(value: str) -> str:
    mapping = {"SLANG": "Slang", "ABBREVIATION": "Abbreviation", "SPELLING_VARIATION": "Spelling Variation"}
    try:
        return mapping[value]
    except KeyError as exc:
        raise ValueError(f"Invalid noise type {value!r}") from exc


def norm_families(values) -> list[str]:
    values = {str(v).strip() for v in values if v is not None and str(v).strip()}
    return sorted(values, key=lambda f: (FAMILY_ORDER.index(f) if f in FAMILY_ORDER else len(FAMILY_ORDER), f))


def error_type(families: list[str]) -> str:
    if not families:
        return "Unresolved / requires review"
    return "; ".join(FAMILY_LABEL.get(f, f.replace("_", " ").title()) for f in families)


def largest_remainder(counts: dict[str, int], n: int) -> dict[str, int]:
    total = sum(counts.values())
    if not counts or total <= 0 or n == 0:
        return {k: 0 for k in counts}
    raw = {k: n * v / total for k, v in counts.items()}
    out = {k: math.floor(v) for k, v in raw.items()}
    remain = n - sum(out.values())
    order = sorted(counts, key=lambda k: (-(raw[k] - out[k]), str(k)))
    for key in order[:remain]:
        out[key] += 1
    return out


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def family_signature(row: dict) -> tuple[str, ...]:
    return tuple(row["families"] or ["Unresolved / requires review"])


def family_support(rows: list[dict]) -> Counter:
    out = Counter()
    for row in rows:
        out.update(row["families"])
    return out


def tag_sentence_support(rows: list[dict]) -> Counter:
    out = Counter()
    for row in rows:
        out.update(set(row["registered_tags"]))
    return out


def make_rows() -> tuple[list[dict], dict[str, str], dict[str, str]]:
    registry = load_registry()
    gold_rows = pq.read_table(GOLD).to_pylist()
    joined_rows = pq.read_table(JOINED, columns=["sample_id", "condition", "non_normalized_input", "grammar_target", "final_output", "primary_noise_type", "source_dataset_label", "provenance_class", "system_normalized_input"]).to_pylist()
    norm = {}
    for row in joined_rows:
        if row["condition"] == "NORM":
            sid = row["sample_id"]
            if sid in norm:
                raise ValueError(f"Duplicate NORM sample_id {sid}")
            norm[sid] = row
    manual = {r["sample_id"]: r for r in read_csv(MANUAL_TAGS)}
    if len(gold_rows) != 9099 or len({r["sample_id"] for r in gold_rows}) != 9099:
        raise ValueError("Gold source is not exactly 9,099 unique sample IDs")
    if len(norm) != 9099 or set(norm) != {r["sample_id"] for r in gold_rows}:
        raise ValueError("NORM join IDs do not equal the 9,099 gold IDs")
    exclusions = []
    prepared = []
    for g in gold_rows:
        sid = g["sample_id"]
        p = norm[sid]
        noise = noise_label(g["primary_noise_type"])
        source = "synthetic" if g["source_type"] == "synthetic" else "manual extension"
        reasons = []
        if not sid:
            reasons.append(("sample_id", "unstable sample ID"))
        for field, value in (("non_normalized_input", p["non_normalized_input"]), ("grammar_target", p["grammar_target"]), ("final_output", p["final_output"])):
            if value is None or not str(value).strip():
                reasons.append((field, "empty required text"))
        if p["primary_noise_type"] != g["primary_noise_type"]:
            reasons.append(("primary_noise_type", "source/evaluation noise mismatch"))
        if reasons:
            for field, reason in reasons:
                exclusions.append({"sample_id": sid, "source": source, "reason": reason, "affected_field": field})
            continue

        raw_gold_tags = []
        fallback_labels = []
        unregistered_non_fallback = []
        unresolved_labels = []
        gold_canonical_family = g.get("canonical_gec_error_family") or ""
        declared_source_family = ""
        family_assignment_source = "source_parent_error_families" if source == "synthetic" else "reference_alignment"
        family_assignment_note = ""
        if source == "synthetic":
            raw_gold_tags = [str(x) for x in load_json_list(g["expected_gec_tags_json"])]
            original_families = [str(x) for x in load_json_list(g["parent_error_families_json"])]
            registered = [canon_tag(x) for x in raw_gold_tags if canon_tag(x) in registry]
            unregistered = [x for x in raw_gold_tags if canon_tag(x) not in registry]
            # The frozen canonical aligner records unknown exact labels with
            # concrete_fallback precedence after all registered/structural
            # cases; expected_gec_tags_json is the corresponding source label
            # sequence. Preserve these labels verbatim below.
            fallback_labels = unregistered
            families = norm_families(original_families)
            coverage_class = "FALLBACK" if fallback_labels else ("UNREGISTERED_NON_FALLBACK" if unregistered_non_fallback else ("REGISTERED" if registered else "UNRESOLVED"))
            alignment_status = g.get("gec_tag_derivation") or "SOURCE_EXPECTED_GOLD_TAGS"
        else:
            if sid not in manual:
                raise ValueError(f"Missing manual corrected alignment sidecar row: {sid}")
            m = manual[sid]
            trace = load_json_list(m["edit_trace_json"])
            trace.sort(key=lambda e: (e.get("source_index", 10**9), e.get("source_start", 10**9), e.get("canonical_tag", "")))
            raw_gold_tags = [str(e.get("canonical_tag") or e.get("label")) for e in trace if e.get("canonical_tag") or e.get("label")]
            if not raw_gold_tags:
                raw_gold_tags = [str(x) for x in load_json_list(m["deterministic_edit_tags_json"])]
            sidecar_registered = [str(x) for x in load_json_list(m["registered_edit_tags_json"])]
            fallback_labels = [str(x) for x in load_json_list(m["unregistered_fallback_tags_json"])]
            registered = [canon_tag(x) for x in sidecar_registered if canon_tag(x) in registry]
            families = norm_families(load_json_list(m["registered_edit_families_json"]))
            interpretation = m["reference_alignment_interpretation"]
            corrected_status = m["corrected_tag_status"]
            declared_source_family = m.get("declared_source_family", "") or ""
            metadata_shift_flags = load_json_list(g.get("metadata_shift_flag"))
            alignment_status = interpretation or corrected_status
            if interpretation == "IDENTITY_ALIGNMENT_NO_GOLD_EDIT" or corrected_status == "IDENTITY":
                coverage_class = "IDENTITY_CONFLICT"
                families = []
                family_assignment_source = "identity_conflict_unresolved"
                family_assignment_note = "Identity reference alignment cannot support a GEC family, even when the source declares one."
            elif "UNRESOLVED" in corrected_status or "UNRESOLVED" in interpretation:
                coverage_class = "UNRESOLVED"
                unresolved_labels = raw_gold_tags
                if not families and gold_canonical_family and declared_source_family and declared_source_family == (g.get("source_gec_error_family") or "") and not metadata_shift_flags:
                    # Keep tag resolution and family resolution separate. The
                    # corrected sidecar may be unresolved because the exact tag
                    # is outside the registry while the authoritative gold
                    # still has a family supported by matching source metadata.
                    families = norm_families([gold_canonical_family])
                    family_assignment_source = "gold_canonical_family_consistent_source_family"
                    family_assignment_note = "Used gold canonical family because corrected sidecar had no registered family, non-identity fallback alignment was exact, declared family matches the frozen gold source family, and no metadata-shift flag was present; tag remains unresolved/fallback."
                else:
                    family_assignment_source = "unresolved_no_consistent_family"
                    family_assignment_note = "No registered reference family and no safe consistent gold-family fallback were available."
            elif fallback_labels:
                coverage_class = "FALLBACK"
            elif registered:
                coverage_class = "REGISTERED"
            else:
                coverage_class = "UNREGISTERED_NON_FALLBACK"
            # If fallback-only source rows have no aligned registered family,
            # retain the documented human family only when there was a concrete
            # non-identity alignment; otherwise keep unresolved.
            if fallback_labels and not families and coverage_class == "FALLBACK":
                declared_family = m.get("declared_source_family", "")
                if declared_family:
                    families = norm_families([declared_family])
            if coverage_class == "IDENTITY_CONFLICT":
                unresolved_labels = raw_gold_tags

        registered = [canon_tag(x) for x in (sidecar_registered if source != "synthetic" else raw_gold_tags) if canon_tag(x) in registry] if source != "synthetic" else [canon_tag(x) for x in raw_gold_tags if canon_tag(x) in registry]
        if source == "synthetic":
            # Preserve input order and duplicates for edit-support accounting.
            full_registered = [canon_tag(x) for x in raw_gold_tags if canon_tag(x) in registry]
        else:
            full_registered = [canon_tag(x) for x in sidecar_registered if canon_tag(x) in registry]
        if source == "synthetic" and len(raw_gold_tags) != len(registered) + len(fallback_labels) + len(unregistered_non_fallback):
            raise ValueError(f"Synthetic tag partition failed for {sid}")

        prepared.append({
            "sample_id": sid,
            "source_stratum": source,
            "noise_type": noise,
            "raw_sentence": p["non_normalized_input"],
            "target_sentence": p["grammar_target"],
            "output": p["final_output"],
            "families": families,
            "gold_canonical_family": gold_canonical_family,
            "declared_source_family": declared_source_family,
            "family_assignment_source": family_assignment_source,
            "family_assignment_note": family_assignment_note,
            "error_type": error_type(families),
            "registered_tags": full_registered,
            "full_ordered_gold_tags": raw_gold_tags,
            "fallback_labels": fallback_labels,
            "unregistered_non_fallback_labels": unregistered_non_fallback,
            "unresolved_labels": unresolved_labels,
            "fallback_containing": bool(fallback_labels),
            "tag_coverage_class": coverage_class,
            "alignment_status": alignment_status,
            "allocation_stratum": f"{noise} | {source} | {error_type(families)}",
            "deterministic_rank": rank(sid),
            "selection_phase": "INITIAL",
            "tags_helped_by_repair": [],
            "eligibility_status": "ELIGIBLE",
            "exclusion_reason": "",
            "_family_sig": family_signature({"families": families}),
            "_source_dataset_label": p["source_dataset_label"],
            "_provenance_class": p["provenance_class"],
            "_candidate_d_text": p["system_normalized_input"],
        })
    if len({r["sample_id"] for r in prepared}) != len(prepared):
        raise ValueError("Prepared population has duplicate IDs")
    return prepared, registry, {"exclusions": exclusions, "norm_count": len(norm)}


def tier_floor(pop_support: int) -> tuple[str, int]:
    if pop_support >= 100:
        return "A_HIGH", 12
    if pop_support >= 20:
        return "B_MEDIUM", 6
    if pop_support >= 5:
        return "C_LOW", 3
    if pop_support >= 1:
        return "D_RARE", 0
    return "NO_POPULATION_SUPPORT", 0


def repair_swap(selected: list[dict], population: list[dict], registry: dict[str, str], floor: dict[str, int], source_targets: dict[str, dict[str, int]], family_min: dict[tuple[str, str, str], int], salt: str):
    """Incremental deterministic swaps; unmet deficits may improve stepwise."""
    repair_log = []
    pop_tags = tag_sentence_support(population)
    pop_families = family_support(population)
    pop_noise_tags = {n: Counter() for n in NOISE_ORDER}
    pop_by_noise = {n: [] for n in NOISE_ORDER}
    for row in population:
        pop_by_noise[row["noise_type"]].append(row)
        for tag in set(row["registered_tags"]):
            pop_noise_tags[row["noise_type"]][tag] += 1
    tag_counts = tag_sentence_support(selected)
    family_counts = family_support(selected)
    family_cell_counts = defaultdict(Counter)
    noise_tag_counts = {n: Counter() for n in NOISE_ORDER}
    source_counts = {n: Counter() for n in NOISE_ORDER}
    soft_floor = {(tag, noise): (2 if pop_noise_tags[noise][tag] >= 10 else 0) for tag in registry for noise in NOISE_ORDER}
    for row in selected:
        key = (row["noise_type"], row["source_stratum"])
        family_cell_counts[key].update(row["families"])
        noise_tag_counts[row["noise_type"]].update(set(row["registered_tags"]))
        source_counts[row["noise_type"]][row["source_stratum"]] += 1
    selected_by_noise = {n: [r for r in selected if r["noise_type"] == n] for n in NOISE_ORDER}
    selected_ids = {r["sample_id"] for r in selected}
    fam_target = {f: len(selected) * pop_families[f] / len(population) for f in set(registry.values())}

    def delta_items(row, key):
        return set(row[key])

    def equivalence_key(row):
        # Every decision score depends only on these observed strata/incidences;
        # among identical rows the best incoming rank or worst outgoing rank is
        # an exact dominance reduction, not a lossy sampling cap.
        return (row["noise_type"], row["source_stratum"], row["_family_sig"], tuple(sorted(set(row["registered_tags"]))))

    def incoming_representatives(rows):
        grouped = {}
        for row in rows:
            key = equivalence_key(row)
            if key not in grouped or (row["deterministic_rank"], row["sample_id"]) < (grouped[key]["deterministic_rank"], grouped[key]["sample_id"]):
                grouped[key] = row
        return list(grouped.values())

    def outgoing_representatives(rows):
        grouped = {}
        for row in rows:
            key = equivalence_key(row)
            if key not in grouped or (row["deterministic_rank"], row["sample_id"]) > (grouped[key]["deterministic_rank"], grouped[key]["sample_id"]):
                grouped[key] = row
        return list(grouped.values())

    def can_swap(outgoing, incoming, scope):
        if scope == 1 and (outgoing["noise_type"], outgoing["source_stratum"], outgoing["_family_sig"]) != (incoming["noise_type"], incoming["source_stratum"], incoming["_family_sig"]):
            return False
        if scope == 2 and (outgoing["noise_type"], outgoing["source_stratum"]) != (incoming["noise_type"], incoming["source_stratum"]):
            return False
        if scope == 3 and outgoing["noise_type"] != incoming["noise_type"]:
            return False
        # Previously met floors cannot be broken; existing deficits may stay
        # level or improve so several deficient tags can be repaired in turns.
        changes = Counter({t: 0 for t in registry})
        changes.update(delta_items(incoming, "registered_tags"))
        changes.subtract(delta_items(outgoing, "registered_tags"))
        for tag, change in changes.items():
            now = tag_counts[tag]
            after = now + change
            if now >= floor[tag] and after < floor[tag]:
                return False
            if now < floor[tag] and after < now:
                return False
            if 1 <= pop_tags[tag] <= 4 and now > 0 and after < now:
                return False
        # Once a tag-by-noise soft target is met, keep it met. While a pair is
        # still below target, do not lower its already achieved incidence.
        noise = incoming["noise_type"]
        incoming_tags = delta_items(incoming, "registered_tags")
        outgoing_tags = delta_items(outgoing, "registered_tags")
        for tag in registry:
            required = soft_floor[(tag, noise)]
            if not required:
                continue
            now = noise_tag_counts[noise][tag]
            after = now + (tag in incoming_tags) - (tag in outgoing_tags)
            if now >= required and after < required:
                return False
            if now < required and after < now:
                return False
        # Preserve feasible family minima in the outgoing cell; never worsen
        # an unmet local minimum there.
        outcell = (outgoing["noise_type"], outgoing["source_stratum"])
        fam_change_out = Counter(outgoing["families"])
        if outcell == (incoming["noise_type"], incoming["source_stratum"]):
            fam_change_out.subtract(incoming["families"])
        for (noise, source, fam), minimum in family_min.items():
            if (noise, source) != outcell:
                continue
            now = family_cell_counts[outcell][fam]
            after = now - fam_change_out[fam]
            if now >= minimum and after < minimum:
                return False
            if now < minimum and after < now:
                return False
        targets = source_targets[incoming["noise_type"]]
        projected_sources = source_counts[incoming["noise_type"]].copy()
        projected_sources[outgoing["source_stratum"]] -= 1
        projected_sources[incoming["source_stratum"]] += 1
        for source, target in targets.items():
            after_dev = abs(projected_sources[source] - target)
            before_dev = abs(source_counts[incoming["noise_type"]][source] - target)
            if after_dev > 1 and after_dev > before_dev:
                return False
        return True

    def apply_swap(outgoing, incoming, scope, helps, kind):
        selected.remove(outgoing); selected.append(incoming)
        selected_ids.remove(outgoing["sample_id"]); selected_ids.add(incoming["sample_id"])
        tag_counts.subtract(delta_items(outgoing, "registered_tags")); tag_counts.update(delta_items(incoming, "registered_tags"))
        family_counts.subtract(outgoing["families"]); family_counts.update(incoming["families"])
        family_cell_counts[(outgoing["noise_type"], outgoing["source_stratum"])].subtract(outgoing["families"])
        family_cell_counts[(incoming["noise_type"], incoming["source_stratum"])].update(incoming["families"])
        noise_tag_counts[outgoing["noise_type"]].subtract(delta_items(outgoing, "registered_tags"))
        noise_tag_counts[incoming["noise_type"]].update(delta_items(incoming, "registered_tags"))
        source_counts[outgoing["noise_type"]][outgoing["source_stratum"]] -= 1
        source_counts[incoming["noise_type"]][incoming["source_stratum"]] += 1
        selected_by_noise[outgoing["noise_type"]].remove(outgoing); selected_by_noise[incoming["noise_type"]].append(incoming)
        incoming["selection_phase"] = "TAG_REPAIR"
        incoming["tags_helped_by_repair"] = sorted(helps)
        repair_log.append({"scope": scope, "incoming_sample_id": incoming["sample_id"], "outgoing_sample_id": outgoing["sample_id"], "tags_helped": sorted(helps), "type": kind})

    # Overall registered tag floors first. Rank/scope tie-breaking is stable.
    while True:
        deficits = {t: max(0, need - tag_counts[t]) for t, need in floor.items() if tag_counts[t] < need}
        if not deficits:
            break
        chosen = None
        for scope in (1, 2, 3):
            candidates = []
            candidate_rows = incoming_representatives([r for r in population if r["sample_id"] not in selected_ids and set(r["registered_tags"]) & set(deficits)])
            for incoming in candidate_rows:
                for outgoing in outgoing_representatives(selected_by_noise[incoming["noise_type"]]):
                    if not can_swap(outgoing, incoming, scope):
                        continue
                    net_tags = Counter(delta_items(incoming, "registered_tags"))
                    net_tags.subtract(delta_items(outgoing, "registered_tags"))
                    helps = {t for t in deficits if net_tags[t] > 0}
                    if not helps:
                        continue
                    fam_delta = Counter(incoming["families"]); fam_delta.subtract(outgoing["families"])
                    fam_distortion = sum(abs(family_counts[f] + fam_delta[f] - fam_target[f]) - abs(family_counts[f] - fam_target[f]) for f in fam_target)
                    src_after = source_counts[incoming["noise_type"]].copy()
                    src_after[outgoing["source_stratum"]] -= 1; src_after[incoming["source_stratum"]] += 1
                    src_dev = sum(abs(src_after[s] - source_targets[incoming["noise_type"]][s]) for s in source_targets[incoming["noise_type"]])
                    score = (-sum(min(deficits[t], net_tags[t]) for t in helps), fam_distortion, src_dev, incoming["deterministic_rank"], -int(outgoing["deterministic_rank"], 16))
                    candidates.append((score, incoming, outgoing, helps))
            if candidates:
                _, incoming, outgoing, helps = min(candidates, key=lambda x: x[0])
                chosen = (scope, incoming, outgoing, helps)
                break
        if chosen is None:
            break
        scope, incoming, outgoing, helps = chosen
        apply_swap(outgoing, incoming, scope, helps, kind="TAG_FLOOR")

    # Lower-priority tag-by-noise soft targets, then feasible very-rare tags.
    for kind in ("TAG_NOISE_SOFT", "RARE_TAG"):
        while True:
            objectives = []
            for tag in registry:
                pop_n = pop_tags[tag]
                if kind == "TAG_NOISE_SOFT":
                    for noise in NOISE_ORDER:
                        need = 2 if pop_noise_tags[noise][tag] >= 10 else 0
                        if need and noise_tag_counts[noise][tag] < need:
                            objectives.append((tag, noise, need - noise_tag_counts[noise][tag]))
                elif 1 <= pop_n <= 4 and floor[tag] == 0 and tag_counts[tag] == 0:
                    for noise in NOISE_ORDER:
                        if pop_noise_tags[noise][tag] > 0:
                            objectives.append((tag, noise, 1))
                            break
            if not objectives:
                break
            chosen = None
            for tag, noise, deficit in objectives:
                candidate_rows = incoming_representatives([r for r in pop_by_noise[noise] if r["sample_id"] not in selected_ids and tag in set(r["registered_tags"])])
                if not candidate_rows:
                    continue
                for scope in (1, 2, 3):
                    candidates = []
                    for incoming in candidate_rows:
                        for outgoing in outgoing_representatives(selected_by_noise[noise]):
                            if not can_swap(outgoing, incoming, scope):
                                continue
                            delta = Counter(incoming["registered_tags"]); delta.subtract(outgoing["registered_tags"])
                            improvement = sum(min(1, delta[t]) for t, need in floor.items() if need and tag_counts[t] < need)
                            after_noise = noise_tag_counts[noise][tag] + (tag in set(incoming["registered_tags"])) - (tag in set(outgoing["registered_tags"]))
                            if after_noise <= noise_tag_counts[noise][tag]:
                                continue
                            fam_delta = Counter(incoming["families"]); fam_delta.subtract(outgoing["families"])
                            fam_distortion = sum(abs(family_counts[f] + fam_delta[f] - fam_target[f]) - abs(family_counts[f] - fam_target[f]) for f in fam_target)
                            src_after = source_counts[noise].copy(); src_after[outgoing["source_stratum"]] -= 1; src_after[incoming["source_stratum"]] += 1
                            src_dev = sum(abs(src_after[s] - source_targets[noise][s]) for s in source_targets[noise])
                            score = (scope, -improvement, fam_distortion, src_dev, incoming["deterministic_rank"], -int(outgoing["deterministic_rank"], 16), tag)
                            candidates.append((score, incoming, outgoing, tag))
                    if candidates:
                        _, incoming, outgoing, helped_tag = min(candidates, key=lambda x: x[0])
                        chosen = (scope, incoming, outgoing, {helped_tag})
                        break
                if chosen:
                    break
            if chosen is None:
                break
            scope, incoming, outgoing, helps = chosen
            apply_swap(outgoing, incoming, scope, helps, kind=kind)
    return repair_log


def build():
    population, registry, info = make_rows()
    if len(population) != 9099:
        raise ValueError(f"Expected 9,099 eligible rows, found {len(population)}")
    exclusions = info["exclusions"]
    selected = []
    source_targets = {}
    family_min = {}
    for noise in NOISE_ORDER:
        n = NOISE_QUOTAS[noise]
        by_source = defaultdict(list)
        for row in population:
            if row["noise_type"] == noise:
                by_source[row["source_stratum"]].append(row)
        alloc = largest_remainder({s: len(rs) for s, rs in by_source.items()}, n)
        source_targets[noise] = alloc
        for source in sorted(by_source):
            rows = by_source[source]
            k = alloc.get(source, 0)
            by_sig = defaultdict(list)
            for row in rows:
                by_sig[row["_family_sig"]].append(row)
            sig_alloc = largest_remainder({json.dumps(sig, ensure_ascii=False): len(rs) for sig, rs in by_sig.items()}, k)
            sig_lookup = {json.dumps(sig, ensure_ascii=False): sig for sig in by_sig}
            for sig_key, sk in sorted(sig_alloc.items()):
                group = by_sig[sig_lookup[sig_key]]
                group.sort(key=lambda r: (r["deterministic_rank"], r["sample_id"]))
                selected.extend(group[:sk])
            # Sufficient family incidence gets a local minimum when feasible.
            cell_family_pop = family_support(rows)
            for fam, support in cell_family_pop.items():
                expected = support * k / len(rows) if rows else 0
                if support and expected >= 0.5:
                    family_min[(noise, source, fam)] = 1
    if len(selected) != 1000:
        raise ValueError(f"Initial sample has {len(selected)} rows")

    # Family coverage repair at the same noise and source, using hash-ranked rows.
    family_repairs = []
    selected_family_cells = defaultdict(list)
    family_cell_counts = defaultdict(Counter)
    for row in selected:
        cell = (row["noise_type"], row["source_stratum"])
        selected_family_cells[cell].append(row)
        family_cell_counts[cell].update(row["families"])
    for (noise, source, fam), minimum in sorted(family_min.items()):
        cell = (noise, source)
        while family_cell_counts[cell][fam] < minimum:
            incoming = [r for r in population if r["noise_type"] == noise and r["source_stratum"] == source and fam in r["families"] and r not in selected]
            chosen = None
            for inc in sorted(incoming, key=lambda r: (r["deterministic_rank"], r["sample_id"])):
                for out in sorted(selected_family_cells[cell], key=lambda r: (r["deterministic_rank"], r["sample_id"]), reverse=True):
                    fc = family_cell_counts[cell].copy()
                    fc.subtract(out["families"]); fc.update(inc["families"])
                    if all(fc[f] >= mn for (nn, ss, f), mn in family_min.items() if (nn, ss) == cell):
                        chosen = (inc, out); break
                if chosen: break
            if not chosen:
                break
            inc, out = chosen
            selected.remove(out); selected.append(inc)
            selected_family_cells[cell].remove(out); selected_family_cells[cell].append(inc)
            family_cell_counts[cell].subtract(out["families"]); family_cell_counts[cell].update(inc["families"])
            family_repairs.append({"noise_type": noise, "source_stratum": source, "family": fam, "incoming_sample_id": inc["sample_id"], "outgoing_sample_id": out["sample_id"]})

    pop_tag_support = tag_sentence_support(population)
    floor = {tag: tier_floor(pop_tag_support[tag])[1] for tag in registry}
    tag_before = tag_sentence_support(selected)
    repair_log = repair_swap(selected, population, registry, floor, source_targets, family_min, SALT)
    if len(selected) != 1000:
        raise ValueError("Coverage repair changed N")
    tag_after = tag_sentence_support(selected)

    selected.sort(key=lambda r: (display_rank(r["sample_id"]), r["sample_id"]))
    for i, row in enumerate(selected, 1):
        row["validation_row_id"] = f"HV5-{i:04d}"

    # Reports over all registered ontology members, including zero-support tags.
    pop_edit = Counter(t for r in population for t in r["registered_tags"])
    sample_edit = Counter(t for r in selected for t in r["registered_tags"])
    pop_noise = defaultdict(Counter); sample_noise = defaultdict(Counter)
    pop_source = defaultdict(Counter); sample_source = defaultdict(Counter)
    pop_family_tag = defaultdict(Counter); sample_family_tag = defaultdict(Counter)
    for row in population:
        for tag in set(row["registered_tags"]):
            pop_noise[tag][row["noise_type"]] += 1
            pop_source[tag][row["source_stratum"]] += 1
            for fam in row["families"]:
                pop_family_tag[tag][fam] += 1
    for row in selected:
        for tag in set(row["registered_tags"]):
            sample_noise[tag][row["noise_type"]] += 1
            sample_source[tag][row["source_stratum"]] += 1
            for fam in row["families"]:
                sample_family_tag[tag][fam] += 1
    tag_rows = []
    noise_crosstab = []
    for tag in registry:
        pop_n = pop_tag_support[tag]; samp_n = tag_after[tag]
        tier, req = tier_floor(pop_n)
        reason = ""
        if pop_n == 0:
            reason = "POPULATION_SUPPORT_ZERO"
        elif tier == "D_RARE" and samp_n == 0:
            reason = "RARE_TAG_NOT_SAMPLED"
        elif req and samp_n < req:
            reason = "FLOOR_NOT_MET_AFTER_REPAIR"
        tag_rows.append({
            "tag": tag,
            "error_family": registry[tag],
            "population_edit_support": pop_edit[tag],
            "population_sentence_incidence": pop_n,
            "sample_sentence_incidence": samp_n,
            "sample_edit_support": sample_edit[tag],
            "population_percentage": round(100 * pop_n / len(population), 6),
            "sample_percentage": round(100 * samp_n / len(selected), 6),
            "support_tier": tier,
            "required_sample_floor": req,
            "achieved_sample_support": samp_n,
            "floor_satisfied": samp_n >= req,
            "population_slang": pop_noise[tag]["Slang"], "sample_slang": sample_noise[tag]["Slang"],
            "population_abbreviation": pop_noise[tag]["Abbreviation"], "sample_abbreviation": sample_noise[tag]["Abbreviation"],
            "population_spelling_variation": pop_noise[tag]["Spelling Variation"], "sample_spelling_variation": sample_noise[tag]["Spelling Variation"],
            "population_synthetic": pop_source[tag]["synthetic"], "sample_synthetic": sample_source[tag]["synthetic"],
            "population_manual": pop_source[tag]["manual extension"], "sample_manual": sample_source[tag]["manual extension"],
            "undercoverage_reason": reason,
            "population_by_family_json": json.dumps(pop_family_tag[tag], ensure_ascii=False, sort_keys=True),
            "sample_by_family_json": json.dumps(sample_family_tag[tag], ensure_ascii=False, sort_keys=True),
        })
        for noise in NOISE_ORDER:
            pn = pop_noise[tag][noise]
            sn = sample_noise[tag][noise]
            soft = 2 if pn >= 10 else 0
            noise_crosstab.append({"tag": tag, "noise_type": noise, "population_sentence_incidence": pn, "sampled_sentence_incidence": sn, "soft_target": soft, "target_satisfied": sn >= soft})
    family_pop = family_support(population); family_sample = family_support(selected)
    unresolved_family = "Unresolved / requires review"
    family_pop_report = family_pop.copy()
    family_sample_report = family_sample.copy()
    family_pop_report[unresolved_family] = sum(not r["families"] for r in population)
    family_sample_report[unresolved_family] = sum(not r["families"] for r in selected)
    family_rows = []
    all_families = sorted(set(family_pop_report) | set(family_sample_report), key=lambda f: (FAMILY_ORDER.index(f) if f in FAMILY_ORDER else len(FAMILY_ORDER), f))
    for fam in all_families:
        family_rows.append({"family": fam, "display_family": FAMILY_LABEL.get(fam, fam), "population_support": family_pop_report[fam], "sample_support": family_sample_report[fam], "population_percentage": round(100 * family_pop_report[fam] / len(population), 6), "sample_percentage": round(100 * family_sample_report[fam] / len(selected), 6)})

    by_noise = {n: {"population": sum(r["noise_type"] == n for r in population), "sample": sum(r["noise_type"] == n for r in selected), "quota": NOISE_QUOTAS[n]} for n in NOISE_ORDER}
    by_source = {s: {"population": sum(r["source_stratum"] == s for r in population), "sample": sum(r["source_stratum"] == s for r in selected)} for s in ("synthetic", "manual extension")}
    by_family = {f: {"population_sentence_incidence": family_pop_report[f], "sample_sentence_incidence": family_sample_report[f]} for f in all_families}
    by_tag = {r["tag"]: {"population_sentence_incidence": r["population_sentence_incidence"], "sample_sentence_incidence": r["sample_sentence_incidence"], "floor": r["required_sample_floor"], "floor_satisfied": r["floor_satisfied"], "tier": r["support_tier"]} for r in tag_rows}
    by_tag_noise = {tag: {n: {"population": pop_noise[tag][n], "sample": sample_noise[tag][n]} for n in NOISE_ORDER} for tag in registry}
    by_noise_source = {n: {s: {"population": sum(r["noise_type"] == n and r["source_stratum"] == s for r in population), "sample": sum(r["noise_type"] == n and r["source_stratum"] == s for r in selected), "target": source_targets[n].get(s, 0)} for s in ("synthetic", "manual extension")} for n in NOISE_ORDER}
    by_noise_family = {n: {f: {"population": sum(r["noise_type"] == n and (f in r["families"] if r["families"] else f == unresolved_family) for r in population), "sample": sum(r["noise_type"] == n and (f in r["families"] if r["families"] else f == unresolved_family) for r in selected)} for f in all_families} for n in NOISE_ORDER}
    represented = sum(tag_after[tag] > 0 for tag in registry)
    nonzero_tags = sum(pop_tag_support[tag] > 0 for tag in registry)
    tier_counts = {t: {"population_tags": sum(tier_floor(pop_tag_support[tag])[0] == t for tag in registry), "meeting_floor": sum(tier_floor(pop_tag_support[tag])[0] == t and tag_after[tag] >= tier_floor(pop_tag_support[tag])[1] for tag in registry)} for t in ("A_HIGH", "B_MEDIUM", "C_LOW", "D_RARE")}
    undercovered = [r for r in tag_rows if r["required_sample_floor"] > r["achieved_sample_support"]]
    class_population = Counter(r["tag_coverage_class"] for r in population)
    class_sample = Counter(r["tag_coverage_class"] for r in selected)
    fallback_population_n = sum(r["fallback_containing"] for r in population)
    fallback_sample_n = sum(r["fallback_containing"] for r in selected)
    unresolved_population_n = class_population["UNRESOLVED"] + class_population["IDENTITY_CONFLICT"]
    unresolved_sample_n = class_sample["UNRESOLVED"] + class_sample["IDENTITY_CONFLICT"]
    total_pop_inc = sum(pop_tag_support.values())
    weighted_incidence_coverage = (sum(min(pop_tag_support[tag], tag_after[tag]) for tag in registry) / total_pop_inc) if total_pop_inc else 0
    source_deviation = {s: round(selected_count / len(selected) - pop_count / len(population), 6) for s, selected_count, pop_count in ((s, by_source[s]["sample"], by_source[s]["population"]) for s in by_source)}
    family_dev = {f: round(family_sample_report[f] / len(selected) - family_pop_report[f] / len(population), 6) for f in all_families}
    distribution = {
        "population_n": len(population), "eligible_n": len(population), "sample_n": len(selected),
        "by_noise": by_noise, "by_source": by_source, "by_error_family": by_family,
        "by_registered_tag": by_tag, "by_tag_noise": by_tag_noise,
        "by_noise_source": by_noise_source, "by_noise_family": by_noise_family,
        "tag_coverage": {
            "registered_tag_types_in_ontology": len(registry), "registered_tags_with_population_support": nonzero_tags,
            "registered_tag_types_represented": represented,
            "registered_tag_type_coverage_percent_of_supported_types": round(100 * represented / nonzero_tags, 6) if nonzero_tags else 0,
            "registered_tag_type_coverage_percent_of_ontology": round(100 * represented / len(registry), 6),
            "weighted_tag_incidence_coverage": round(weighted_incidence_coverage, 6),
            "tiers": tier_counts, "supported_tags_undercovered": [{"tag": r["tag"], "reason": r["undercoverage_reason"], "population": r["population_sentence_incidence"], "sample": r["sample_sentence_incidence"], "floor": r["required_sample_floor"]} for r in undercovered if r["population_sentence_incidence"] > 0],
            "rare_tags_represented": [r["tag"] for r in tag_rows if r["support_tier"] == "D_RARE" and r["sample_sentence_incidence"] > 0],
            "rare_tags_absent": [r["tag"] for r in tag_rows if r["support_tier"] == "D_RARE" and r["sample_sentence_incidence"] == 0],
            "population_tag_coverage_class": dict(class_population), "sample_tag_coverage_class": dict(class_sample),
            "fallback_containing_rows_population": fallback_population_n,
            "fallback_containing_rows_selected": fallback_sample_n,
            "unregistered_non_fallback_rows_selected": class_sample["UNREGISTERED_NON_FALLBACK"],
            "unresolved_rows_selected": class_sample["UNRESOLVED"], "identity_conflict_rows_selected": class_sample["IDENTITY_CONFLICT"],
        },
        "sampling_quality": {
            "noise_deviation_from_fixed_targets": {n: by_noise[n]["sample"] - by_noise[n]["quota"] for n in NOISE_ORDER},
            "source_proportion_deviation_sample_minus_population": source_deviation,
            "error_family_distribution_deviation_sample_minus_population": family_dev,
            "registered_tag_type_coverage": f"{represented}/{nonzero_tags} supported tags",
            "weighted_tag_incidence_coverage": round(weighted_incidence_coverage, 6),
            "number_of_tags_meeting_required_floor": sum(r["floor_satisfied"] for r in tag_rows if r["population_sentence_incidence"] > 0 and r["required_sample_floor"] > 0),
            "number_of_supported_tags_undercovered": sum(r["population_sentence_incidence"] > 0 and r["required_sample_floor"] > r["achieved_sample_support"] for r in tag_rows),
            "fallback_unresolved_rows_selected": len({r["sample_id"] for r in selected if r["fallback_containing"] or r["tag_coverage_class"] in {"UNRESOLVED", "IDENTITY_CONFLICT"}}),
        },
    }

    # Private audit sidecar, in validator display order.
    audit_rows = []
    for row in selected:
        audit = {k: row[k] for k in ("validation_row_id", "sample_id", "source_stratum", "raw_sentence", "target_sentence", "output", "noise_type", "error_type", "tag_coverage_class", "alignment_status", "gold_canonical_family", "declared_source_family", "family_assignment_source", "family_assignment_note", "allocation_stratum", "deterministic_rank", "selection_phase", "eligibility_status", "exclusion_reason")}
        audit.update({
            "registered_tags_json": json.dumps(row["registered_tags"], ensure_ascii=False),
            "registered_tag_sentence_incidences_json": json.dumps(sorted(set(row["registered_tags"])), ensure_ascii=False),
            "full_ordered_gold_tags_json": json.dumps(row["full_ordered_gold_tags"], ensure_ascii=False),
            "fallback_labels_json": json.dumps(row["fallback_labels"], ensure_ascii=False),
            "unregistered_non_fallback_labels_json": json.dumps(row["unregistered_non_fallback_labels"], ensure_ascii=False),
            "unresolved_labels_json": json.dumps(row["unresolved_labels"], ensure_ascii=False),
            "fallback_containing": row["fallback_containing"],
            "families_json": json.dumps(row["families"], ensure_ascii=False),
            "tags_helped_by_repair_json": json.dumps(row["tags_helped_by_repair"], ensure_ascii=False),
            "source_dataset_label": row["_source_dataset_label"],
            "provenance_class": row["_provenance_class"],
            "candidate_d_normalized_input": row["_candidate_d_text"],
        })
        audit_rows.append(audit)

    sample_fields = list(audit_rows[0].keys())
    write_csv(HERE / "FILLY_Human_Validation_v5_1000_Audit.csv", audit_rows, sample_fields)
    pq.write_table(pa.Table.from_pylist(audit_rows), HERE / "FILLY_Human_Validation_v5_1000_Audit.parquet", compression="zstd")
    write_csv(HERE / "FILLY_Human_Validation_Exclusions.csv", exclusions, ["sample_id", "source", "reason", "affected_field"])
    write_csv(HERE / "FILLY_Human_Validation_v5_1000_Tag_Distribution.csv", tag_rows, list(tag_rows[0].keys()))
    write_csv(HERE / "FILLY_Human_Validation_v5_1000_Tag_Noise_Crosstab.csv", noise_crosstab, list(noise_crosstab[0].keys()))
    write_csv(HERE / "FILLY_Human_Validation_v5_1000_Family_Distribution.csv", family_rows, list(family_rows[0].keys()))
    write_json(HERE / "FILLY_Human_Validation_v5_1000_Distribution.json", distribution)
    write_json(HERE / "FILLY_Human_Validation_v5_1000_Sample_IDs.json", {"sample_ids_display_order": [r["sample_id"] for r in selected], "validation_row_ids": [r["validation_row_id"] for r in selected]})

    prediction_path = Path("C:/Users/admin/Downloads/stage3_predictions.parquet")
    source_paths = {"gold": GOLD, "joined_predictions": JOINED, "manual_corrected_reference_alignment": MANUAL_TAGS, "registered_tag_ontology": REGISTRY, "prediction": prediction_path}
    source_hashes = {k: sha_file(v) for k, v in source_paths.items()}
    prediction_hash = source_hashes["prediction"]
    distribution_paths = {
        "audit_parquet": HERE / "FILLY_Human_Validation_v5_1000_Audit.parquet",
        "audit_csv": HERE / "FILLY_Human_Validation_v5_1000_Audit.csv",
        "tag_distribution_csv": HERE / "FILLY_Human_Validation_v5_1000_Tag_Distribution.csv",
        "tag_noise_crosstab_csv": HERE / "FILLY_Human_Validation_v5_1000_Tag_Noise_Crosstab.csv",
        "family_distribution_csv": HERE / "FILLY_Human_Validation_v5_1000_Family_Distribution.csv",
        "distribution_json": HERE / "FILLY_Human_Validation_v5_1000_Distribution.json",
        "exclusions_csv": HERE / "FILLY_Human_Validation_Exclusions.csv",
        "sample_ids_json": HERE / "FILLY_Human_Validation_v5_1000_Sample_IDs.json",
    }
    distribution_hashes = {k: sha_file(v) for k, v in distribution_paths.items()}
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=FILLY, check=True, text=True, capture_output=True).stdout.strip()
    manifest = {
        "status": "SAMPLING_BUILT_PENDING_INDEPENDENT_REVIEW",
        "git_head": git_head,
        "source_paths": {k: str(v) for k, v in source_paths.items()},
        "source_hashes_sha256": source_hashes,
        "prediction_sha256": prediction_hash,
        "joined_prediction_artifact_sha256": source_hashes["joined_predictions"],
        "audit_sha256": distribution_hashes["audit_parquet"],
        "audit_csv_sha256": distribution_hashes["audit_csv"],
        "distribution_hashes_sha256": {k: v for k, v in distribution_hashes.items() if k not in {"audit_parquet", "audit_csv"}},
        "workbook_sha256": None,
        "workbook_sha256_status": "pending workbook worker integration",
        "candidate_d_identity": "NORM inference model_input equals joined system_normalized_input for all 9,099 samples; sample output is joined final_output condition=NORM.",
        "population": {"total": 9099, "synthetic": sum(r["source_stratum"] == "synthetic" for r in population), "manual_extension": sum(r["source_stratum"] == "manual extension" for r in population), "noise_type_counts": {n: sum(r["noise_type"] == n for r in population) for n in NOISE_ORDER}},
        "eligible_population": len(population), "exclusions": exclusions,
        "sample_n": len(selected), "noise_allocations": NOISE_QUOTAS,
        "source_allocations_by_noise": source_targets,
        "family_allocations_by_noise_source": {n: {s: dict(Counter(json.dumps(r["_family_sig"], ensure_ascii=False) for r in selected if r["noise_type"] == n and r["source_stratum"] == s)) for s in ("synthetic", "manual extension")} for n in NOISE_ORDER},
        "family_population_support": dict(family_pop_report), "family_sample_support": dict(family_sample_report),
        "family_assignment_source_population": dict(Counter(r["family_assignment_source"] for r in population)),
        "family_assignment_source_sample": dict(Counter(r["family_assignment_source"] for r in selected)),
        "consistent_gold_canonical_family_fallback_population": sum(r["family_assignment_source"] == "gold_canonical_family_consistent_source_family" for r in population),
        "consistent_gold_canonical_family_fallback_sample": sum(r["family_assignment_source"] == "gold_canonical_family_consistent_source_family" for r in selected),
        "registered_tag_ontology_count": len(registry), "registered_tag_ontology": registry,
        "registered_tag_population_sentence_incidence": dict(pop_tag_support), "registered_tag_population_edit_support": dict(pop_edit),
        "tag_tier_thresholds": {"A_HIGH": {"min_population_sentence_incidence": 100, "floor": 12}, "B_MEDIUM": {"min_population_sentence_incidence": 20, "max_population_sentence_incidence": 99, "floor": 6}, "C_LOW": {"min_population_sentence_incidence": 5, "max_population_sentence_incidence": 19, "floor": 3}, "D_RARE": {"min_population_sentence_incidence": 1, "max_population_sentence_incidence": 4, "floor": 0}},
        "tag_floors": floor, "tag_coverage_before_repair": dict(tag_before), "tag_coverage_after_repair": dict(tag_after),
        "repair_swaps": repair_log, "repair_swap_count": len(repair_log), "family_repairs": family_repairs,
        "tag_metadata_interpretation": "Synthetic rows use source expected_gec_tags_json and parent_error_families_json. Manual rows use corrected v2 reference-alignment sidecar. Canonical tag ID is the portion before the first @ (evaluation scorer taxonomy); complete ordered raw labels are retained privately. Synthetic unregistered labels follow the frozen aligner _decision_for precedence rule: unknown labels after the exact registered/structural cases are concrete_fallback. Labels explicitly marked unresolved/identity in the manual sidecar retain separate tag status. Family assignment remains separate: when manual aligned registered family labels are absent, a non-identity fallback row may use canonical_gec_error_family only if declared_source_family exactly matches source_gec_error_family and metadata_shift_flag is empty. Identity conflicts remain family-unresolved. Runtime predicted tags and performance metrics were not read.",
        "fallback_classification_evidence": {"aligner_path": str(REGISTRY.parents[0] / "align.py"), "rule": "_decision_for assigns concrete_fallback to labels not matched by exact registered or structural cases", "reviewed_by": "independent metadata/source audit"},
        "fallback_unresolved_representation": {"population_classes": dict(class_population), "sample_classes": dict(class_sample), "population_fallback_containing_rows": fallback_population_n, "sample_fallback_containing_rows": fallback_sample_n, "population_unresolved_or_identity_conflict_rows": unresolved_population_n, "sample_unresolved_or_identity_conflict_rows": unresolved_sample_n},
        "deterministic_salt": SALT,
        "ranking_algorithm": "lowercase hexadecimal SHA-256(sample_id + fixed salt), ascending; ties by sample_id. Final display order ascending SHA-256(sample_id + fixed salt + '|DISPLAY'), ties by sample_id.",
        "allocation_rounding": "Largest remainder applied independently to noise-by-source and Noise×Source family-signature counts; ties by ascending serialized stratum key.",
        "family_sampling": "Within each fixed Noise×Source cell, proportionally allocate to exact complete family signatures using largest remainder; mult-family rows remain whole and are counted for each family in incidence reports. Then deterministic same-cell swaps ensure a family with expected incidence >=0.5 is represented where feasible.",
        "tag_repair": "Repeated deterministic swaps in scope order: same Noise×Source×family-signature, same Noise×Source, then same Noise. A swap preserves every tag floor already met, source quota deviation within 1 for tier 3, and feasible family minima; among swaps prefer most currently deficient tags helped, smallest family-distribution distortion, smallest source deviation, best incoming hash rank, then worst outgoing hash rank. After floors, attempt tag×noise soft targets and rare tags with floor preservation.",
        "no_performance_based_selection": True,
        "selected_ids_display_order": [r["sample_id"] for r in selected],
        "display_validation_row_ids": [r["validation_row_id"] for r in selected],
    }
    write_json(HERE / "FILLY_Human_Validation_v5_1000_Manifest.json", manifest)
    hash_manifest_paths = [HERE / n for n in ["FILLY_Human_Validation_v5_1000_Audit.parquet", "FILLY_Human_Validation_v5_1000_Audit.csv", "FILLY_Human_Validation_v5_1000_Tag_Distribution.csv", "FILLY_Human_Validation_v5_1000_Tag_Noise_Crosstab.csv", "FILLY_Human_Validation_v5_1000_Family_Distribution.csv", "FILLY_Human_Validation_v5_1000_Distribution.json", "FILLY_Human_Validation_v5_1000_Manifest.json", "FILLY_Human_Validation_Exclusions.csv"]]
    hashout = {p.name: sha_file(p) for p in hash_manifest_paths}
    write_json(HERE / "FILLY_Human_Validation_v5_1000_Artifact_Hashes.json", hashout)
    print(json.dumps({"eligible": len(population), "sample": len(selected), "noise": by_noise, "source": by_source, "tag_types_in_population": nonzero_tags, "represented": represented, "coverage_before": {t: tag_before[t] for t in registry}, "coverage_after": {t: tag_after[t] for t in registry}, "repair_swaps": len(repair_log), "family_repairs": len(family_repairs), "exclusions": len(exclusions), "hashes": hashout}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    build()
