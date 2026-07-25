"""The human-in-the-loop resolution loop — guide §2, tier 4.

The cascade parks everything it cannot resolve in ``unresolved_skills``. This module is the
other half of that loop: a reviewer promotes a queued string to a **new alias** of an
existing skill, a **new skill**, or marks it **junk**. That is how the taxonomy improves
with use rather than staying frozen at import time.

Each resolver does two things in lockstep:

1. **Persists** the decision — mutates ``skills`` / ``skill_aliases`` and stamps the queue
   row (status + resolution + resolved_skill_id + resolved_at) as an audit trail.
2. **Hot-updates** an in-memory :class:`SkillIndex` if one is passed, so a long-running
   server sees the mapping immediately without reloading the ~14k-row index. The CLI path
   passes no index (the next process load rebuilds it from the DB).

All resolvers are keyed by the queue's ``cleaned`` string (its UNIQUE column).
"""

from __future__ import annotations

import sqlite3
from typing import Optional

from . import db
from .store import SkillIndex, SkillMeta
from .text import keys


class ReviewError(ValueError):
    """A resolution could not be applied (unknown queue entry, bad target skill, …)."""


def _require_pending(conn: sqlite3.Connection, cleaned: str) -> sqlite3.Row:
    row = db.get_unresolved(conn, cleaned)
    if row is None:
        raise ReviewError(f"no unresolved entry for cleaned={cleaned!r}")
    if row["status"] != "pending":
        raise ReviewError(
            f"entry {cleaned!r} already {row['status']} "
            f"(resolution={row['resolution']!r}) — nothing to do"
        )
    return row


def resolve_as_alias(
    conn: sqlite3.Connection,
    cleaned: str,
    skill_id: int,
    *,
    index: Optional[SkillIndex] = None,
) -> dict:
    """Attach the queued string to an existing skill as a new alias."""
    row = _require_pending(conn, cleaned)
    meta = conn.execute(
        "SELECT id, canonical_name FROM skills WHERE id = ?", (skill_id,)
    ).fetchone()
    if meta is None:
        raise ReviewError(f"target skill_id={skill_id} does not exist")

    alias_text = row["raw"]
    db.add_alias(conn, skill_id, alias_text, source="manual")
    db.mark_unresolved(conn, cleaned, status="resolved", resolution="alias",
                       resolved_skill_id=skill_id)
    conn.commit()
    if index is not None:
        index.add_alias_live(skill_id, alias_text)
    return {"action": "alias", "cleaned": cleaned, "skill_id": skill_id,
            "canonical_name": meta["canonical_name"], "alias": alias_text}


def resolve_as_new_skill(
    conn: sqlite3.Connection,
    cleaned: str,
    canonical_name: str,
    *,
    category: Optional[str] = "tech",
    index: Optional[SkillIndex] = None,
    embedder=None,
) -> dict:
    """Create a new canonical skill from the queued string and attach it as an alias.

    If an embedder is supplied the new skill also gets a Tier-3 vector so it can be a
    *target* of future semantic matches; without one it still matches exactly via its
    alias (and can be back-filled later by ``scripts/build_embeddings.py``).
    """
    row = _require_pending(conn, cleaned)

    # Guard against silently splitting a concept: if a skill with this canonical name
    # already exists, the reviewer meant "alias", not "new skill".
    existing = db.find_skill_id_by_clean_name(conn, canonical_name)
    if existing is not None:
        raise ReviewError(
            f"a skill named {canonical_name!r} already exists (id={existing}); "
            f"resolve as an alias of it instead"
        )

    skill_id = db.insert_skill(conn, canonical_name, category=category, source="manual")
    alias_text = row["raw"]
    alias_differs = keys(alias_text)[0] != keys(canonical_name)[0]
    if alias_differs:  # e.g. queued "lang chain" -> new skill "LangChain": keep both surfaces
        db.add_alias(conn, skill_id, alias_text, source="manual")

    embedding = None
    if embedder is not None:
        from .indexing import embedding_text

        embedding = embedder.encode([embedding_text(canonical_name, None)])[0]
        db.set_embedding(conn, skill_id, embedding.astype("float32").tobytes())

    db.mark_unresolved(conn, cleaned, status="resolved", resolution="new_skill",
                       resolved_skill_id=skill_id)
    conn.commit()

    if index is not None:
        index.add_skill_live(
            SkillMeta(skill_id, canonical_name, category, None), embedding=embedding
        )
        index.add_alias_live(skill_id, canonical_name)
        if alias_differs:
            index.add_alias_live(skill_id, alias_text)
    return {"action": "new_skill", "cleaned": cleaned, "skill_id": skill_id,
            "canonical_name": canonical_name, "embedded": embedding is not None}


def reject(conn: sqlite3.Connection, cleaned: str) -> dict:
    """Mark a queued string as junk (a typo of nothing, a non-skill, …)."""
    _require_pending(conn, cleaned)
    db.mark_unresolved(conn, cleaned, status="rejected", resolution="junk")
    conn.commit()
    return {"action": "reject", "cleaned": cleaned}


def stats(conn: sqlite3.Connection) -> dict[str, int]:
    counts = db.unresolved_status_counts(conn)
    return {
        "pending": counts.get("pending", 0),
        "resolved": counts.get("resolved", 0),
        "rejected": counts.get("rejected", 0),
        "total": sum(counts.values()),
    }
