"""Strict SHA-256 verification for the self-contained Colab bundle."""
from __future__ import annotations

import hmac
import re
from collections.abc import Callable


def verify_bundle_sha(actual_sha256: str, expected_sha256: str | None,
                      prompt: Callable[[str], str] = input) -> str:
    """Verify a pinned SHA, or prompt for the published digest in the ZIP copy."""
    expected = expected_sha256
    if expected is None:
        expected = prompt("Paste the published bundle ZIP SHA-256 from its .sha256 sidecar: ")
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-fA-F]{64}", expected.strip()) is None:
        raise ValueError("bundle SHA-256 must be exactly 64 hexadecimal characters")
    expected = expected.strip().lower()
    if not hmac.compare_digest(actual_sha256.lower(), expected):
        raise ValueError(f"bundle SHA-256 mismatch: expected {expected}, found {actual_sha256}")
    return expected
