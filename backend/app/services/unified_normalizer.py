"""Opt-in Candidate D text normalizer.

The legacy :class:`FilipinoNormalizer` remains the default runtime API. This
module adapts its curated matcher and established automatic N-gram/DLD method
to a shared candidate, overlap-resolution, and operation-selection pipeline.
Word-level calls intentionally retain the legacy normalizer's semantics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from app.schemas.schemas import NormalizationItem
from app.services import normalizer as native


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MAXIMAL_MAPPING_SET = (
    REPOSITORY_ROOT
    / "reports/normalizer_tuning/one_shot_maximal_curated_sweep/maximal_mapping_set.json"
)
DEFAULT_MAXIMAL_MAPPING_MANIFEST = DEFAULT_MAXIMAL_MAPPING_SET.with_name(
    "maximal_mapping_manifest.json"
)
MAXIMAL_MAPPING_SET_SHA256 = "90ca10d6420aa7d4dc0d155d70f6f25339b3c9691f4b9629765c84f3ba357bdb"
STRONG_CONFIDENCE_MARGIN = 3
OPERATION_BUDGET = 1
FROZEN_BASE_RESOURCE_SHA256 = {
    "rules.json": "90a255b552f86a5a12d5f1651213d85e903573d3b32147a9a987adabd3f26138",
    "vocabulary.txt": "31a2d2af1e0bff834778bffbdd297ad416ee6770056c1a992dc942b57f31b58c",
    "curated_mappings.json": "e93b86277d628765b4a3afd55220cf9535bdbb5cca9a87b145b2593d54bd608f",
}


@dataclass(frozen=True, slots=True)
class NormalizationCandidate:
    """A provider proposal with declarative resolver and selector policy."""

    candidate_id: str
    kind: str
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
    selectable: bool
    selection_priority: int
    selection_key: tuple[Any, ...]
    decision_reason: str
    status: str = "GENERATED"
    suppressed_by: tuple[str, ...] = ()
    suppression_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["source_ids"] = list(self.source_ids)
        value["suppressed_by"] = list(self.suppressed_by)
        value["selection_key"] = list(self.selection_key)
        return value


@dataclass(frozen=True, slots=True)
class CandidateResolution:
    candidates: tuple[NormalizationCandidate, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"candidates": [item.to_dict() for item in self.candidates]}


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    text: str
    selected: NormalizationCandidate | None
    candidates: tuple[NormalizationCandidate, ...]
    suppressed: tuple[NormalizationCandidate, ...]
    operation_budget: int = OPERATION_BUDGET

    @property
    def operation_count(self) -> int:
        return int(self.selected is not None)

    @property
    def operation_budget_outcome(self) -> str:
        return "ONE_OPERATION_SELECTED" if self.selected else "NO_ELIGIBLE_OPERATION"

    def to_dict(self) -> dict[str, Any]:
        return {
            "normalized_text": self.text,
            "operation_count": self.operation_count,
            "selected_operation": self.selected.to_dict() if self.selected else None,
            "candidates": [item.to_dict() for item in self.candidates],
            "suppressed_alternatives": [item.to_dict() for item in self.suppressed],
            "operation_budget": self.operation_budget,
            "operation_budget_outcome": self.operation_budget_outcome,
        }


def _overlaps(left_start: int, left_end: int, right_start: int, right_end: int) -> bool:
    return left_start < right_end and left_end > right_start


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


def _rule_category(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    category = value.casefold()
    if category.endswith("_curated"):
        category = category[: -len("_curated")]
    return category


def _curated_policy(start: int, end: int, source: str, replacement: str) -> tuple[int, tuple[Any, ...]]:
    # Candidate D priority and tie-breaking live in provider policy data.
    return 0, (start, end, source.casefold(), replacement.casefold())


def _automatic_policy(
    start: int,
    end: int,
    source: str,
    replacement: str,
    confidence: dict[str, int | float | None] | None,
) -> tuple[int, tuple[Any, ...]]:
    evidence = confidence or {}
    margin = evidence.get("margin")
    return 1, (
        int(evidence.get("best_dld") or 0),
        -float("inf") if margin is None else -float(margin),
        int(evidence.get("candidate_count") or 0),
        -float(evidence.get("best_rule_weight") or 0.0),
        start,
        end,
        source.casefold(),
        replacement.casefold(),
    )


def _confidence(event: dict[str, object]) -> dict[str, int | float | None] | None:
    best_dld = event.get("best_dld")
    if best_dld is None:
        return None
    ranked = event.get("ranked_candidates") or []
    best_weight = None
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


def _provider_event_sink(
    native_normalizer: native.FilipinoNormalizer,
    request_events: list[dict[str, object]],
    *,
    forward_to_public_callback: bool = True,
) -> CallableType:
    """Build an isolated callback for one request without changing the singleton."""
    callback = native_normalizer.diagnostic_callback

    def collect(event: dict[str, object]) -> None:
        # Keep an internal copy safe from mutation by caller callbacks.
        request_events.append(copy.deepcopy(event))
        if callback is not None and forward_to_public_callback:
            callback(copy.deepcopy(event))

    return collect


CallableType = Any


class CuratedCandidateProvider:
    """Exact whole-form provider; carries no learned confidence evidence."""

    @staticmethod
    def provide(text: str, source_normalizer: native.FilipinoNormalizer) -> list[NormalizationCandidate]:
        if not source_normalizer.use_curated_mappings or source_normalizer._curated_pattern is None:
            return []
        protected = native._protected_spans(text)
        result: list[NormalizationCandidate] = []
        for match in source_normalizer._curated_pattern.finditer(text):
            start, end = match.span()
            if any(_overlaps(start, end, left, right) for left, right in protected):
                continue
            source = match.group()
            mapping = source_normalizer.curated_mappings.get(native._curated_form_key(source))
            if mapping is None:
                continue
            replacement = native._apply_case(source, str(mapping["normalized"]))
            category = _rule_category(mapping.get("category"))
            provenance = f"CURATED_{category.upper().replace(' ', '_')}" if category else "CURATED_UNCLASSIFIED"
            rule_value = mapping.get("source_id")
            rule_id = str(rule_value) if rule_value is not None else None
            raw_source_ids = mapping.get("source_ids", [rule_id] if rule_id else [])
            source_ids = tuple(str(item) for item in raw_source_ids if item is not None)
            no_op = replacement == source
            priority, key = _curated_policy(start, end, source, replacement)
            result.append(NormalizationCandidate(
                candidate_id=_stable_candidate_id("CURATED", start, end, source, replacement, provenance, rule_id),
                kind="CURATED", start=start, end=end, source=source, replacement=replacement,
                provenance=provenance, rule_category=category, rule_id=rule_id,
                source_ids=source_ids, confidence=None, eligible=not no_op, no_op=no_op,
                blocks_overlaps=True, selectable=not no_op, selection_priority=priority,
                selection_key=key,
                decision_reason="identity_rule_masks_span" if no_op else "exact_curated_match",
            ))
        return result


class AutomaticNgramCandidateProvider:
    """Adapter for the established automatic N-gram/DLD implementation."""

    @staticmethod
    def provide(text: str, source_normalizer: native.FilipinoNormalizer) -> list[NormalizationCandidate]:
        if not text:
            return []
        protected = native._protected_spans(text)
        curated_spans = []
        if source_normalizer.use_curated_mappings and source_normalizer._curated_pattern is not None:
            curated_spans = [
                match.span()
                for match in source_normalizer._curated_pattern.finditer(text)
                if not any(_overlaps(*match.span(), left, right) for left, right in protected)
            ]
        automatic_normalizer = copy.copy(source_normalizer)
        events: list[dict[str, object]] = []
        result: list[NormalizationCandidate] = []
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
            # The legacy diagnostic callback does not see automatic tokens
            # masked by an exact curated match. Candidate enumeration still
            # evaluates them so the shared resolver can record suppression.
            masked_by_curated = any(
                _overlaps(start, end, left, right) for left, right in curated_spans
            )
            automatic_normalizer.diagnostic_callback = _provider_event_sink(
                source_normalizer,
                events,
                forward_to_public_callback=not masked_by_curated,
            )
            events.clear()
            suggestion, _distance = automatic_normalizer._normalize_automatic(source)
            if not events:
                raise RuntimeError("automatic normalizer emitted no diagnostic event")
            event = events[-1]
            reason = str(event.get("decision_reason") or "unknown")
            accepted = bool(event.get("eligible")) and suggestion != source
            candidate_surface = suggestion
            if not accepted:
                best_candidate = event.get("best_candidate")
                if not isinstance(best_candidate, str) or not best_candidate:
                    continue
                candidate_surface = native._apply_case(source, best_candidate)
            else:
                candidate_surface = native._apply_case(source, suggestion)
            no_op = candidate_surface == source
            confidence = _confidence(event)
            priority, key = _automatic_policy(start, end, source, candidate_surface, confidence)
            result.append(NormalizationCandidate(
                candidate_id=_stable_candidate_id("AUTO_NGRAM", start, end, source, candidate_surface, "AUTO_NGRAM", None),
                kind="AUTO_NGRAM", start=start, end=end, source=source,
                replacement=candidate_surface, provenance="AUTO_NGRAM", rule_category=None,
                rule_id=None, source_ids=(), confidence=confidence,
                eligible=accepted and not no_op, no_op=no_op, blocks_overlaps=False,
                selectable=accepted and not no_op, selection_priority=priority,
                selection_key=key, decision_reason=reason,
            ))
        return result


class CandidateOverlapResolver:
    """Resolve spans solely from candidate blocking capabilities."""

    @staticmethod
    def resolve(candidates: Iterable[NormalizationCandidate]) -> CandidateResolution:
        items = list(candidates)
        blockers = [candidate for candidate in items if candidate.blocks_overlaps]
        resolved: list[NormalizationCandidate] = []
        for candidate in items:
            matching = tuple(
                blocker.candidate_id
                for blocker in blockers
                if blocker.candidate_id != candidate.candidate_id
                and not (candidate.blocks_overlaps and blocker.blocks_overlaps)
                and _overlaps(candidate.start, candidate.end, blocker.start, blocker.end)
            )
            if matching:
                resolved.append(replace(
                    candidate,
                    eligible=False,
                    selectable=False,
                    status="OVERLAP_SUPPRESSED" if candidate.eligible else "INELIGIBLE",
                    suppressed_by=matching,
                    suppression_reason="overlaps_blocking_candidate",
                ))
            elif candidate.blocks_overlaps and candidate.no_op and not candidate.selectable:
                resolved.append(replace(candidate, status="IDENTITY_BLOCKER"))
            elif candidate.eligible and candidate.selectable:
                resolved.append(replace(candidate, status="ELIGIBLE"))
            else:
                resolved.append(replace(candidate, status="INELIGIBLE"))
        return CandidateResolution(tuple(resolved))


class DeterministicCandidateSelector:
    """Select by candidate-provided priority and total-order ranking key."""

    @staticmethod
    def select(
        resolution: CandidateResolution,
        operation_budget: int = OPERATION_BUDGET,
    ) -> tuple[tuple[NormalizationCandidate, ...], tuple[NormalizationCandidate, ...]]:
        if type(operation_budget) is not int or operation_budget < 0:
            raise ValueError("operation_budget must be a non-negative integer")
        candidates = list(resolution.candidates)
        eligible = [
            candidate for candidate in candidates
            if candidate.eligible and candidate.selectable and candidate.status == "ELIGIBLE"
        ]
        selected_ids = {
            item.candidate_id
            for item in sorted(
                eligible,
                key=lambda item: (item.selection_priority, item.selection_key, item.start, item.end, item.candidate_id),
            )[:operation_budget]
        }
        finalized = []
        for candidate in candidates:
            if candidate.candidate_id in selected_ids:
                finalized.append(replace(candidate, status="SELECTED"))
            elif candidate.status == "ELIGIBLE":
                finalized.append(replace(
                    candidate,
                    status="OPERATION_BUDGET_SUPPRESSED",
                    suppression_reason="one_operation_budget",
                ))
            else:
                finalized.append(candidate)
        selected = tuple(item for item in finalized if item.status == "SELECTED")
        suppressed = tuple(item for item in finalized if item.status != "SELECTED")
        return selected, suppressed


class UnifiedFilipinoNormalizer:
    """Opt-in Candidate D text path around native normalizer resources."""

    def __init__(
        self,
        normalizer: native.FilipinoNormalizer,
        *,
        legacy_normalizer: native.FilipinoNormalizer | None = None,
    ):
        self.normalizer = normalizer
        self._legacy_normalizer = legacy_normalizer or normalizer

    def generate_candidates(self, text: str) -> list[NormalizationCandidate]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return (
            CuratedCandidateProvider.provide(text, self.normalizer)
            + AutomaticNgramCandidateProvider.provide(text, self.normalizer)
        )

    def normalize_with_trace(self, text: str) -> NormalizationResult:
        generated = self.generate_candidates(text)
        resolution = CandidateOverlapResolver.resolve(generated)
        selected, suppressed = DeterministicCandidateSelector.select(resolution)
        output = text
        if selected:
            operation = selected[0]
            output = text[:operation.start] + operation.replacement + text[operation.end:]
        candidates = tuple(sorted((*selected, *suppressed), key=lambda item: (
            item.start, item.end, item.kind, item.candidate_id,
        )))
        return NormalizationResult(
            text=output,
            selected=selected[0] if selected else None,
            candidates=candidates,
            suppressed=suppressed,
        )

    def normalize_text(self, text: str) -> tuple[str, list[NormalizationItem]]:
        result = self.normalize_with_trace(text)
        if result.selected is None:
            return result.text, []
        candidate = result.selected
        strategy = "curated_rule" if candidate.kind == "CURATED" else "ngram_dld"
        item = NormalizationItem(
            word=candidate.source,
            suggestion=candidate.replacement,
            start=candidate.start,
            end=candidate.end,
            type="normalization",
            confidence=0.0,
            # Keep the existing response category contract; source category is
            # available in the private trace's rule_category field.
            category="spelling_variation",
            strategy=strategy,
            source_id=candidate.rule_id if strategy == "curated_rule" else None,
        )
        return result.text, [item]

    def normalize(self, text: str) -> list[NormalizationItem]:
        """Compatibility API matching FilipinoNormalizer.normalize()."""
        _normalized, changes = self.normalize_text(text)
        return changes

    def normalize_word(self, word: str) -> str:
        """Retain the legacy unrestricted word-level behavior."""
        return self._legacy_normalizer.normalize_word(word)

    def explain_word(self, word: str) -> dict[str, object]:
        """Retain the legacy word-level explanation contract."""
        return self._legacy_normalizer.explain_word(word)


def _accepted_mapping_records(payload: dict[str, Any]) -> list[tuple[str, str, str]]:
    accepted = payload.get("accepted", payload.get("accepted_mappings"))
    if not isinstance(accepted, dict):
        raise ValueError("mapping set must contain an accepted object")
    aliases = {
        "abbreviation": "abbreviation",
        "spelling": "spelling_variation",
        "spelling_variation": "spelling_variation",
    }
    records = []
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


def inject_candidate_d_mapping_set(
    normalizer: native.FilipinoNormalizer,
    mapping_set: dict[str, Any],
) -> native.FilipinoNormalizer:
    """Add the frozen Candidate D forms to a private normalizer instance."""
    mappings = {key: dict(value) for key, value in normalizer.curated_mappings.items()}
    seen: set[str] = set()
    for category, noisy, canonical in _accepted_mapping_records(mapping_set):
        key = native._curated_form_key(noisy)
        if key in seen:
            raise ValueError(f"duplicate or cross-category curated source {noisy!r}")
        seen.add(key)
        if key in mappings:
            prior = str(mappings[key].get("normalized", "")).casefold()
            if prior != canonical.casefold():
                raise ValueError(f"curated target collision at {noisy!r}: {prior!r} vs {canonical!r}")
            continue
        digest = hashlib.sha256(f"maximal_curated\0{category}\0{key}\0{canonical}".encode("utf-8")).hexdigest()[:16]
        source_id = f"maximal_curated:{category}:{digest}"
        mappings[key] = {
            "normalized": canonical,
            "source_id": source_id,
            "source_ids": [source_id],
            "category": f"{category}_curated",
        }
    normalizer.curated_mappings = mappings
    normalizer._curated_pattern = normalizer._compile_curated_pattern(mappings)
    return normalizer


def build_candidate_d_normalizer(
    mapping_set_path: Path | str = DEFAULT_MAXIMAL_MAPPING_SET,
    mapping_manifest_path: Path | str = DEFAULT_MAXIMAL_MAPPING_MANIFEST,
    *,
    artifact_dir: Path | str = native._ARTIFACT_DIR,
    rules_path: Path | str | None = None,
    vocabulary_path: Path | str | None = None,
    metadata_path: Path | str | None = None,
    curated_mappings_path: Path | str | None = None,
) -> UnifiedFilipinoNormalizer:
    """Load frozen Candidate D resources without changing any artifact file."""
    mapping_path = Path(mapping_set_path)
    manifest_path = Path(mapping_manifest_path)
    payload = json.loads(mapping_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    if digest != MAXIMAL_MAPPING_SET_SHA256 or manifest.get("mapping_set_sha256") != digest:
        raise ValueError("frozen Candidate D maximal mapping-set SHA-256 mismatch")
    if manifest.get("frozen_before_stage3") is not True or manifest.get("mapping_set_mutable_after_freeze") is not False:
        raise ValueError("maximal mapping set is not certified frozen")
    base_rules_path, base_vocabulary_path, _base_metadata_path, base_curated_path = (
        native._resolve_artifact_paths(
            artifact_dir,
            rules_path,
            vocabulary_path,
            metadata_path,
            curated_mappings_path,
        )
    )
    for file_path, resource_name in (
        (base_rules_path, "rules.json"),
        (base_vocabulary_path, "vocabulary.txt"),
        (base_curated_path, "curated_mappings.json"),
    ):
        expected = FROZEN_BASE_RESOURCE_SHA256[resource_name]
        actual = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if expected != actual:
            raise ValueError(f"frozen Candidate D {resource_name} SHA-256 mismatch: {file_path}")
    normalizer = native.FilipinoNormalizer(
        artifact_dir,
        rules_path=rules_path,
        vocabulary_path=vocabulary_path,
        metadata_path=metadata_path,
        curated_mappings_path=curated_mappings_path,
        max_edit_distance=2,
        minimum_token_length_for_dld2=5,
        confidence_min_dld_margin=STRONG_CONFIDENCE_MARGIN,
    )
    # Keep the base mapping table and legacy word-level gates before injecting
    # Candidate D's additional text rules.
    legacy_normalizer = copy.copy(normalizer)
    legacy_normalizer.minimum_token_length_for_dld2 = None
    legacy_normalizer.confidence_min_dld_margin = None
    inject_candidate_d_mapping_set(normalizer, payload)
    return UnifiedFilipinoNormalizer(normalizer, legacy_normalizer=legacy_normalizer)
