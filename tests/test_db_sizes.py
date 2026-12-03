"""Tests for scripts/db_sizes.py that need no database (the formatting only)."""

import pytest

from scripts.db_sizes import kb


@pytest.mark.parametrize(
    ("n_bytes", "expected"),
    [(0, "0 kB"), (1024, "1 kB"), (9_494_528, "9,272 kB"), (26_279_936, "25,664 kB")],
)
def test_kb_rounds_to_whole_kibibytes_with_separators(n_bytes: int, expected: str) -> None:
    """Byte counts print as whole kB with thousands separators, as docs/DEPLOY.md shows them."""
    assert kb(n_bytes) == expected
