from dataclasses import dataclass


@dataclass(frozen=True)
class NormalizationItem:
    word: str
    suggestion: str
    start: int
    end: int
    type: str = "normalization"
    confidence: float = 0.0
    category: str = "abbreviation"
    strategy: str = "ngram_dld"
    source_id: str | None = None
