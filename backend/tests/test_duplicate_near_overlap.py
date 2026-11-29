"""Compare indexed near-overlap retrieval to a complete pairwise calculation."""

import importlib.util
from pathlib import Path


SPEC = importlib.util.spec_from_file_location(
    "duplicate_near", Path(__file__).resolve().parents[1] / "scripts" / "audit_duplicate_near_overlap.py"
)
near = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(near)


def test_index_returns_every_pair_meeting_the_explicit_jaccard_threshold():
    long = " ".join(f"salita{i}" for i in range(40))
    changed = "iba " + " ".join(long.split()[1:])
    train = [long, "ang bata", "siya", "Ibang pangungusap ito."]
    dev = [changed, "Ang bata", "siya", "Lubos na kakaiba."]
    expected = set()
    for left in train:
        for right in dev:
            a, b = near.shingles(left), near.shingles(right)
            if len(a & b) / len(a | b) >= .9:
                expected.add((left, right))
    actual = {(row["train_target"], row["dev_target"]) for row in near.near_matches(train, dev)}
    assert actual == expected
    assert (long, changed) in actual
    assert ("ang bata", "Ang bata") in actual


def test_similarity_is_explicitly_casefolded_and_punctuation_insensitive():
    assert near.shingles("Ang bata ay masaya!") == near.shingles("ang bata ay masaya.")
    assert near.shingles("isa") != near.shingles("dalawa")
