"""Build canonical-skill embeddings into the DB (shared by the import scripts)."""

from __future__ import annotations

import sqlite3
from typing import Optional

import numpy as np


def embedding_text(name: str, description: Optional[str]) -> str:
    """Text embedded per skill: canonical name + a slice of its description (guide §2)."""
    desc = (description or "").strip()
    return f"{name}. {desc[:300]}" if desc else name


def build_embeddings(
    conn: sqlite3.Connection,
    embedder=None,
    *,
    batch_size: int = 64,
    limit: Optional[int] = None,
    missing_only: bool = False,
    show_progress: bool = True,
) -> int:
    """Encode skills' text and store the float32 unit vector as a BLOB.

    ``missing_only`` embeds just the rows without a vector — the cheap back-fill for skills
    the review loop added via ``new`` without ``--embed``, so they become Tier-3 targets.
    """
    if embedder is None:
        from .embeddings import get_embedder

        embedder = get_embedder()

    sql = "SELECT id, canonical_name, description FROM skills"
    if missing_only:
        sql += " WHERE embedding IS NULL"
    if limit:
        sql += f" LIMIT {int(limit)}"
    rows = conn.execute(sql).fetchall()
    if not rows:
        return 0

    texts = [embedding_text(r["canonical_name"], r["description"]) for r in rows]
    vecs = embedder.encode(texts, batch_size=batch_size, show_progress_bar=show_progress)
    updates = [
        (np.asarray(vecs[i], dtype=np.float32).tobytes(), int(rows[i]["id"]))
        for i in range(len(rows))
    ]
    conn.executemany("UPDATE skills SET embedding = ? WHERE id = ?", updates)
    conn.commit()
    return len(updates)
