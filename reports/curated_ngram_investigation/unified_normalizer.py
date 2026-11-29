"""Isolated source-aware candidate pipeline for curated/N-gram parity work.

This experimental module is intentionally outside the application runtime. It
uses the native FilipinoNormalizer artifacts and its _normalize_automatic
function, while independently enumerating curated spans and automatic tokens.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Literal


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPOSITORY_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services import normalizer as native  # noqa: E402


DEFAULT_MAXIMAL_MAPPING_SET = (
    REPOSITORY_ROOT
    / "reports/normalizer_tuning/one_shot_maximal_curated_sweep/maximal_mapping_set.json"
)
DEFAULT_MAXIMAL_MAPPING_MANIFEST = DEFAULT_MAXIMAL_MAPPING_SET.with_name(
    "maximal_mapping_manifest.json"
)
MAXIMAL_MAPPING_SET_SHA256 = "90ca10d6420aa7d4dc0d155d70f6f25339b3c9691f4b9629765c84f3ba357bdb"
STRONG_CONFIDENCE_MARGIN = 3


@dataclass(frozen=True, slots=True)
class NormalizationCandidate:
    """One source-specific rule match or automatic token proposal."""

    candidate_id: str
    kind: Literal["CURATED", "AUTO_NGRAM"]
    start: int
    end: int
    source: str
    replacement: str
    provenance: str
    rule_category: str | None
    rule_id: str | None
    source_ids: tuple[str, ...]
    confidence: dict[str, int | float | None] | None
    eligible: bool
    no_op: bool
    blocks_overlaps: bool
    decision_reason: str
    status: str = "GENERATED"
    suppressed_by: tuple[str, ...] = ()
    suppression_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["source_ids"] = list(self.source_ids)
        result["suppressed_by"] = list(self.suppressed_by)
        return result


@dataclass(frozen=True, slots=True)
class CandidateResolution:
    """Candidates after span conflicts have been marked."""

    candidates: tuple[NormalizationCandidate, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"candidates": [candidate.to_dict() for candidate in self.candidates]}


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    """Accessible normalized output and a complete selection trace."""

    text: str
    selected: NormalizationCandidate | None
    candidates: tuple[NormalizationCandidate, ...]
    suppressed: tuple[NormalizationCandidate, ...]
    operation_budget_outcome: str
    operation_budget: int = 1

    @property
    def operation_count(self) -> int:
        return int(self.selected is not None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "normalized_text": self.text,
            "operation_count": self.operation_count,
            "selected_operation": self.selected.to_dict() if self.selected else None,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "suppressed_alternatives": [candidate.to_dict() for candidate in self.suppressed],
            "operation_budget": self.operation_budget,
            "operation_budget_outcome": self.operation_budget_outcome,
        }


def _stable_candidate_id(
    kind: str,
    start: int,
    end: int,
    source: str,
    replacement: str,
    provenance: str,
    rule_id: str | None,
) -> str:
    payload = "\0".join(
        (kind, str(start), str(end), source, replacement, provenance, rule_id or "")
    ).encode("utf-8")
    return f"{kind.lower()}:{hashlib.sha256(payload).hexdigest()[:16]}"


def _overlaps(left_start: int, left_end: int, right_start: int, right_end: int) -> bool:
    return left_start < right_end and left_end > right_start


def _rule_category(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    category = value.casefold()
    if category.endswith("_curated"):
        category = category[: -len("_curated")]
    return category


def _curated_provenance(category: str | None) -> str:
    if category:
        return f"CURATED_{category.upper().replace(' ', '_')}"
    return "CURATED_UNCLASSIFIED"


def _candidate_confidence(event: dict[str, object]) -> dict[str, int | float | None] | None:
    best_dld = event.get("best_dld")
    if best_dld is None:
        return None
    ranked = event.get("ranked_candidates") or []
    best_weight: float | None = None
    if isinstance(ranked, list) and ranked and isinstance(ranked[0], dict):
        weight = ranked[0].get("rule_weight")
        if weight is not None:
            best_weight = float(weight)
    margin = event.get("dld_margin")
    return {
        "best_dld": int(best_dld),
        "margin": None if margin is None else int(margin),
        "candidate_count": int(event.get("candidate_count") or 0),
        "best_rule_weight": best_weight,
    }


def _automatic_key(candidate: NormalizationCandidate) -> tuple[Any, ...]:
    confidence = candidate.confidence or {}
    margin = confidence.get("margin")
    margin_rank = float("inf") if margin is None else float(margin)
    return (
        int(confidence.get("best_dld") or 0),
        -margin_rank,
        int(confidence.get("candidate_count") or 0),
        -float(confidence.get("best_rule_weight") or 0.0),
        candidate.start,
        candidate.end,
        candidate.source.casefold(),
        candidate.replacement.casefold(),
    )


def _curated_tie_break(candidate: NormalizationCandidate) -> tuple[Any, ...]:
    return (
        candidate.start,
        candidate.end,
        candidate.source.casefold(),
        candidate.replacement.casefold(),
    )


# Candidate D's source priority and source-specific deterministic tie-breaks
# are data here; the selector does not embed a curated-first conditional.
SOURCE_SELECTION_POLICY: dict[str, dict[str, Any]] = {
    "CURATED": {"priority": 0, "tie_break": "curated_position"},
    "AUTO_NGRAM": {"priority": 1, "tie_break": "automatic_confidence"},
}
TIE_BREAK_STRATEGIES = {
    "curated_position": _curated_tie_break,
    "automatic_confidence": _automatic_key,
}


def _total_key(candidate: NormalizationCandidate) -> tuple[Any, ...]:
    policy = SOURCE_SELECTION_POLICY[candidate.kind]
    tie_break = TIE_BREAK_STRATEGIES[policy["tie_break"]]
    return (policy["priority"], *tie_break(candidate))


def generate_candidates(
    text: str,
    normalizer: native.FilipinoNormalizer,
) -> list[NormalizationCandidate]:
    """Generate curated and automatic proposals without calling normalize_text.

    Every exact curated match is recorded, including an identity replacement.
    Identity matches still block automatic candidates over that span, matching
    the native text pass's exact-match masking behavior.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text:
        return []

    protected = native._protected_spans(text)
    candidates: list[NormalizationCandidate] = []

    pattern = normalizer._curated_pattern if normalizer.use_curated_mappings else None
    if pattern is not None:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(_overlaps(start, end, left, right) for left, right in protected):
                continue
            source = match.group()
            key = native._curated_form_key(source)
            mapping = normalizer.curated_mappings.get(key)
            if mapping is None:
                continue
            replacement = native._apply_case(source, str(mapping["normalized"]))
            category = _rule_category(mapping.get("category"))
            rule_id_value = mapping.get("source_id")
            rule_id = str(rule_id_value) if rule_id_value is not None else None
            raw_ids = mapping.get("source_ids", [rule_id] if rule_id else [])
            source_ids = tuple(str(value) for value in raw_ids if value is not None)
            no_op = replacement == source
            candidates.append(
                NormalizationCandidate(
                    candidate_id=_stable_candidate_id(
                        "CURATED", start, end, source, replacement,
                        _curated_provenance(category), rule_id,
                    ),
                    kind="CURATED",
                    start=start,
                    end=end,
                    source=source,
                    replacement=replacement,
                    provenance=_curated_provenance(category),
                    rule_category=category,
                    rule_id=rule_id,
                    source_ids=source_ids,
                    confidence=None,
                    eligible=not no_op,
                    no_op=no_op,
                    blocks_overlaps=True,
                    decision_reason="identity_rule_masks_span" if no_op else "exact_curated_match",
                )
            )

    # Generate automatic token candidates independently of curated matching.
    # The common overlap resolver below applies curated precedence afterwards.
    automatic_normalizer = copy.copy(normalizer)
    previous_callback = normalizer.diagnostic_callback
    current_events: list[dict[str, object]] = []

    def collect_event(event: dict[str, object]) -> None:
        current_events.append(event)
        if previous_callback is not None:
            previous_callback(event)

    # A shallow clone avoids mutating the callback on a normalizer instance
    # that another request or diagnostic consumer may share.
    automatic_normalizer.diagnostic_callback = collect_event
    index = 0
    while index < len(text):
        if not text[index].isalpha():
            index += 1
            continue
        start = index
        index += 1
        while index < len(text) and native._is_word_letter(text[index]):
            index += 1
        end = index

        if (start > 0 and (text[start - 1].isdigit() or text[start - 1] == "_")) or (
            end < len(text) and (text[end].isdigit() or text[end] == "_")
        ):
            continue
        if any(_overlaps(start, end, left, right) for left, right in protected):
            continue

        source = text[start:end]
        current_events = []
        suggestion, _distance = automatic_normalizer._normalize_automatic(source)

        if not current_events:
            # _normalize_automatic is expected to emit one decision event when
            # a callback is installed. Fail closed if that contract changes.
            raise RuntimeError("native automatic normalizer emitted no diagnostic event")
        event = current_events[-1]
        reason = str(event.get("decision_reason") or "unknown")
        accepted = bool(event.get("eligible")) and suggestion != source
        candidate_surface = suggestion
        if not accepted:
            best_candidate = event.get("best_candidate")
            if isinstance(best_candidate, str) and best_candidate:
                candidate_surface = native._apply_case(source, best_candidate)
            else:
                continue
        else:
            candidate_surface = native._apply_case(source, suggestion)

        no_op = candidate_surface == source
        confidence = _candidate_confidence(event)
        candidates.append(
            NormalizationCandidate(
                candidate_id=_stable_candidate_id(
                    "AUTO_NGRAM", start, end, source, candidate_surface,
                    "AUTO_NGRAM", None,
                ),
                kind="AUTO_NGRAM",
                start=start,
                end=end,
                source=source,
                replacement=candidate_surface,
                provenance="AUTO_NGRAM",
                rule_category=None,
                rule_id=None,
                source_ids=(),
                confidence=confidence,
                eligible=accepted and not no_op,
                no_op=no_op,
                blocks_overlaps=False,
                decision_reason=reason,
            )
        )

    return sorted(candidates, key=lambda item: (item.start, item.end, item.kind, item.candidate_id))


def resolve_overlaps(
    candidates: Iterable[NormalizationCandidate],
) -> CandidateResolution:
    """Apply the source-aware shared span conflict policy.

    Exact curated matches suppress every overlapping automatic proposal,
    including proposals overlapping an identity/no-op curated match. Native
    tokenization and curated finditer matching already make same-source types
    non-overlapping, so this is the only current Candidate D span collision.
    """
    candidate_list = list(candidates)
    blockers = [candidate for candidate in candidate_list if candidate.blocks_overlaps]
    resolved: list[NormalizationCandidate] = []
    for candidate in candidate_list:
        if candidate.kind == "AUTO_NGRAM":
            by = tuple(
                blocker.candidate_id
                for blocker in blockers
                if _overlaps(candidate.start, candidate.end, blocker.start, blocker.end)
            )
            if by:
                resolved.append(
                    replace(
                        candidate,
                        eligible=False,
                        status=("OVERLAP_SUPPRESSED" if candidate.eligible else "INELIGIBLE"),
                        suppressed_by=by,
                        suppression_reason="overlaps_curated_match",
                    )
                )
                continue
        if candidate.kind == "CURATED" and candidate.no_op:
            resolved.append(replace(candidate, status="IDENTITY_BLOCKER"))
        elif candidate.eligible:
            resolved.append(replace(candidate, status="ELIGIBLE"))
        else:
            resolved.append(replace(candidate, status="INELIGIBLE"))
    return CandidateResolution(tuple(resolved))


def select_candidate(resolution: CandidateResolution) -> tuple[
    NormalizationCandidate | None, tuple[NormalizationCandidate, ...]
]:
    """Select at most one candidate using Candidate D's frozen priority key."""
    candidates = list(resolution.candidates)
    eligible = [
        candidate
        for candidate in candidates
        if candidate.eligible and not candidate.no_op and candidate.status == "ELIGIBLE"
    ]
    selected_raw = min(eligible, key=_total_key) if eligible else None
    selected_id = selected_raw.candidate_id if selected_raw else None
    final_candidates: list[NormalizationCandidate] = []
    for candidate in candidates:
        if candidate.candidate_id == selected_id:
            final_candidates.append(replace(candidate, status="SELECTED"))
        elif candidate.status == "ELIGIBLE":
            final_candidates.append(
                replace(
                    candidate,
                    status="OPERATION_BUDGET_SUPPRESSED",
                    suppression_reason="one_operation_budget",
                )
            )
        else:
            final_candidates.append(candidate)
    final_selected = next(
        (candidate for candidate in final_candidates if candidate.status == "SELECTED"),
        None,
    )
    suppressed = tuple(candidate for candidate in final_candidates if candidate.status != "SELECTED")
    return final_selected, suppressed


class UnifiedNormalizer:
    """Experimental common-candidate pipeline around native normalization resources."""

    def __init__(self, normalizer: native.FilipinoNormalizer):
        self.normalizer = normalizer

    def generate_candidates(self, text: str) -> list[NormalizationCandidate]:
        return generate_candidates(text, self.normalizer)

    def resolve_overlaps(
        self, candidates: Iterable[NormalizationCandidate]
    ) -> CandidateResolution:
        return resolve_overlaps(candidates)

    def select_candidate(
        self, resolution: CandidateResolution
    ) -> tuple[NormalizationCandidate | None, tuple[NormalizationCandidate, ...]]:
        return select_candidate(resolution)

    def normalize(self, text: str) -> NormalizationResult:
        generated = self.generate_candidates(text)
        resolution = self.resolve_overlaps(generated)
        selected, suppressed = self.select_candidate(resolution)
        output = text
        if selected is not None:
            output = text[: selected.start] + selected.replacement + text[selected.end :]
        # Include selector-updated states, including the selected record, so
        # the row trace is deterministic and directly inspectable.
        if selected is not None:
            final_candidates = tuple(
                sorted((*suppressed, selected), key=lambda item: (item.start, item.end, item.kind, item.candidate_id))
            )
        else:
            final_candidates = tuple(
                sorted(suppressed, key=lambda item: (item.start, item.end, item.kind, item.candidate_id))
            )
        outcome = "ONE_OPERATION_SELECTED" if selected is not None else "NO_ELIGIBLE_OPERATION"
        return NormalizationResult(
            text=output,
            selected=selected,
            candidates=final_candidates,
            suppressed=suppressed,
            operation_budget_outcome=outcome,
        )


def _accepted_mapping_records(payload: dict[str, Any]) -> list[tuple[str, str, str]]:
    accepted = payload.get("accepted", payload.get("accepted_mappings"))
    if not isinstance(accepted, dict):
        raise ValueError("mapping set must contain an accepted object")
    records: list[tuple[str, str, str]] = []
    aliases = {"abbreviation": "abbreviation", "spelling": "spelling_variation", "spelling_variation": "spelling_variation"}
    for raw_category, values in accepted.items():
        category = aliases.get(str(raw_category).casefold())
        if category is None:
            if values in (None, [], {}):
                continue
            raise ValueError(f"unsupported curated mapping category: {raw_category}")
        if not isinstance(values, list):
            raise ValueError(f"accepted {category} mappings must be a list")
        for item in values:
            if not isinstance(item, dict):
                raise ValueError(f"mapping entry must be an object: {item!r}")
            noisy = item.get("noisy_form", item.get("noisy", item.get("source")))
            canonical = item.get("canonical_form", item.get("canonical", item.get("normalized", item.get("target"))))
            if not isinstance(noisy, str) or not noisy.strip() or not isinstance(canonical, str) or not canonical.strip():
                raise ValueError(f"mapping needs nonempty source and target forms: {item!r}")
            records.append((category, noisy, canonical.strip()))
    return records


def inject_curated_mapping_set(
    normalizer: native.FilipinoNormalizer,
    mapping_set: dict[str, Any],
    *,
    source: str = "maximal_curated",
) -> native.FilipinoNormalizer:
    """Compile a category-labelled curated set into the native exact-rule store."""
    mappings = {key: dict(value) for key, value in normalizer.curated_mappings.items()}
    seen_categories: dict[str, tuple[str, str]] = {}
    for category, noisy, canonical in _accepted_mapping_records(mapping_set):
        key = native._curated_form_key(noisy)
        target = canonical
        prior_category = seen_categories.get(key)
        if prior_category is not None:
            raise ValueError(f"duplicate or cross-category curated source {noisy!r}: {prior_category}")
        seen_categories[key] = (category, target)
        if key in mappings:
            prior_target = str(mappings[key].get("normalized", "")).casefold()
            if prior_target != target.casefold():
                raise ValueError(f"curated target collision at {noisy!r}: {prior_target!r} vs {target!r}")
            continue
        identifier = hashlib.sha256(
            f"{source}\0{category}\0{key}\0{target}".encode("utf-8")
        ).hexdigest()[:16]
        source_id = f"{source}:{category}:{identifier}"
        mappings[key] = {
            "normalized": target,
            "source_id": source_id,
            "source_ids": [source_id],
            "category": f"{category}_curated",
        }
    normalizer.curated_mappings = mappings
    normalizer._curated_pattern = normalizer._compile_curated_pattern(mappings)
    return normalizer


def make_candidate_d_normalizer(
    mapping_set_path: Path | str = DEFAULT_MAXIMAL_MAPPING_SET,
    mapping_manifest_path: Path | str = DEFAULT_MAXIMAL_MAPPING_MANIFEST,
) -> native.FilipinoNormalizer:
    """Build the frozen Candidate D resource/configuration in this isolated path."""
    mapping_path = Path(mapping_set_path)
    manifest_path = Path(mapping_manifest_path)
    payload = json.loads(mapping_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    canonical_hash = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    expected_hash = manifest.get("mapping_set_sha256")
    if expected_hash != canonical_hash or canonical_hash != MAXIMAL_MAPPING_SET_SHA256:
        raise ValueError("frozen Candidate D maximal mapping-set SHA-256 mismatch")
    if manifest.get("frozen_before_stage3") is not True:
        raise ValueError("maximal mapping set is not certified frozen before Stage 3")
    normalizer = native.FilipinoNormalizer(
        max_edit_distance=2,
        minimum_token_length_for_dld2=5,
        confidence_min_dld_margin=STRONG_CONFIDENCE_MARGIN,
    )
    return inject_curated_mapping_set(normalizer, payload)

