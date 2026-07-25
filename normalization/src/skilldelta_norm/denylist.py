"""Known-dangerous fuzzy pairs.

The guide §2 warns that fuzzy matching's failure mode is "confidently wrong matches
like Java -> JavaScript." A high token_sort_ratio cutoff (92) blocks most, but a few
short, lexically-similar names for genuinely different skills can still slip through.
Any pair listed here is rejected at Tier 2 even if it clears the threshold.

Keys are compared in ``clean()`` form (casefolded, edge-trimmed).
"""

from __future__ import annotations

# Order-insensitive pairs that must never fuzzy-match each other.
_DENY_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"java", "javascript"}),
        frozenset({"c", "c++"}),
        frozenset({"c", "c#"}),
        frozenset({"c++", "c#"}),
        frozenset({"r", "ruby"}),
        frozenset({"r", "rust"}),
        frozenset({"react", "react native"}),
        frozenset({"angular", "angularjs"}),
    }
)


def is_denied(a: str, b: str) -> bool:
    """True if matching cleaned key ``a`` to cleaned key ``b`` is explicitly forbidden."""
    return frozenset({a, b}) in _DENY_PAIRS
