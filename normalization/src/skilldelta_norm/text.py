"""Text canonicalization for Tier 1 (exact) matching.

Two keys are derived from every surface string, both for stored aliases (at import
time) and for incoming queries (at lookup time), so the comparison is apples-to-apples:

* ``clean``  — casefold + NFKC + whitespace/edge-punctuation normalization.
* ``squash`` — additionally removes *internal* separators (space . _ - /) so
  "node.js" / "node js" / "nodejs" collapse to one key.

Crucially, ``+`` and ``#`` are preserved, so "C++", "C#", "F#" never collapse into
"C". Blindly stripping all punctuation is the classic normalization bug this avoids.
"""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE = re.compile(r"\s+")
# Punctuation stripped only from the OUTER edges of a string (never the interior).
_EDGE_PUNCT = " \t\r\n\"'`.,;:!?()[]{}<>|/\\"
# Internal separators removed to build the squash key. Deliberately excludes + and #.
_INTERNAL_SEP = re.compile(r"[ ._/\\-]+")


def clean(s: str | None) -> str:
    """Normalize a surface string to the primary exact-match key."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = s.casefold()
    s = _WHITESPACE.sub(" ", s).strip()
    s = s.strip(_EDGE_PUNCT)
    return _WHITESPACE.sub(" ", s).strip()


def squash(s: str | None) -> str:
    """A stricter key: `clean` with internal separators removed (keeps + and #)."""
    return _INTERNAL_SEP.sub("", clean(s))


def keys(s: str | None) -> tuple[str, str]:
    """Return ``(clean_key, squash_key)`` for a surface string."""
    c = clean(s)
    return c, _INTERNAL_SEP.sub("", c)


# Qualifiers that resume text glues onto a skill but that don't change which skill it is.
_LABEL_PREFIX = re.compile(r"^[^:]{1,40}:\s+")          # "Technical Skills: Python" -> "Python"
_TRAILING_PAREN = re.compile(r"\s*\([^)]*\)\s*$")       # "Python (advanced)" -> "Python"
_TRAILING_VERSION = re.compile(r"\s+v?\d+(?:\.\d+)*\s*$")  # "React 18", "Python 3.11" -> base

# A '/' with an alphanumeric on both sides marks a multi-skill compound ("HTML/CSS",
# "AWS/GCP/Azure"): more than one skill glued together. See is_compound / DECISIONS.md D23.
_COMPOUND_SLASH = re.compile(r"\w\s*/\s*\w")


def base_form(s: str | None) -> str:
    """Strip surface qualifiers that don't change the skill identity: a leading section label
    (``Technical Skills: Python``), a trailing parenthetical (``SQL (intermediate)``), and a
    trailing version number (``Node.js 20``). Used only as a Tier-1 *fallback* on an exact miss
    (see cascade), so it never overrides a direct hit and never touches stored keys. It does
    NOT split compound strings like ``HTML/CSS`` — that policy is the caller's (DECISIONS D23).
    """
    if not s:
        return ""
    out = _LABEL_PREFIX.sub("", s.strip())
    out = _TRAILING_PAREN.sub("", out)
    out = _TRAILING_VERSION.sub("", out)
    return out.strip()


def is_compound(s: str | None) -> bool:
    """True if the string looks like a multi-skill compound joined by '/' (``HTML/CSS``,
    ``JavaScript/TypeScript``, ``AWS/GCP/Azure``). Such a string names *more than one* skill —
    splitting it is the extraction layer's job, not normalization's (whose contract is one
    skill or None). The cascade uses this to refuse fuzzy/embedding on a compound so it can't
    silently collapse to one arbitrary component; a compound still resolves if it is itself an
    exact alias (``CI/CD``), which is handled by Tier 1 before this check. See DECISIONS.md D23.
    """
    return bool(_COMPOUND_SLASH.search(clean(s)))
