"""SQLite storage for the vocabulary, aliases, embeddings, and unresolved queue.

The schema mirrors the guide §2 Postgres DDL so a later port to Postgres+pgvector is
mechanical: the ``embedding`` BLOB becomes ``VECTOR(768)`` and the in-process NumPy
cosine (see store.py) becomes a pgvector ``<=>`` query. Nothing else changes.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .text import keys

SCHEMA = """
CREATE TABLE IF NOT EXISTS skills (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_name  TEXT NOT NULL,
    canonical_clean TEXT NOT NULL,          -- clean(canonical_name), for supplement attach
    category        TEXT,                   -- ESCO skillType ('skill/competence'|'knowledge') or 'tech'
    reuse_level     TEXT,                   -- ESCO reuseLevel: transversal|cross-sector|sector-specific|occupation-specific
    esco_uri        TEXT,                   -- provenance link, nullable
    description     TEXT,
    source          TEXT NOT NULL DEFAULT 'esco',   -- 'esco' | 'tech_supplement'
    embedding       BLOB                    -- float32 unit vector, nullable
);
CREATE INDEX IF NOT EXISTS idx_skills_clean ON skills(canonical_clean);

CREATE TABLE IF NOT EXISTS skill_aliases (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    skill_id   INTEGER NOT NULL REFERENCES skills(id) ON DELETE CASCADE,
    alias      TEXT NOT NULL,
    norm_key   TEXT NOT NULL,               -- clean(alias)
    squash_key TEXT NOT NULL,               -- squash(alias)
    source     TEXT,                        -- 'canonical' | 'esco' | 'tech_supplement'
    UNIQUE(skill_id, norm_key)
);
CREATE INDEX IF NOT EXISTS idx_alias_norm   ON skill_aliases(norm_key);
CREATE INDEX IF NOT EXISTS idx_alias_squash ON skill_aliases(squash_key);

-- Human-in-the-loop review queue: anything the cascade could not resolve (guide §2 tier 4).
-- A reviewer later promotes an entry to a new alias/skill or marks it junk; the resolution
-- columns record that decision so the queue is an audit trail, not a scratchpad.
CREATE TABLE IF NOT EXISTS unresolved_skills (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    raw               TEXT NOT NULL,
    cleaned           TEXT NOT NULL UNIQUE,
    best_method       TEXT,                        -- nearest-miss tier
    best_score        REAL,                        -- nearest-miss score (0..1)
    count             INTEGER NOT NULL DEFAULT 1,  -- how often this string was seen
    first_seen        TEXT NOT NULL,
    last_seen         TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'pending',  -- 'pending' | 'resolved' | 'rejected'
    resolution        TEXT,                        -- 'alias' | 'new_skill' | 'junk'
    resolved_skill_id INTEGER REFERENCES skills(id) ON DELETE SET NULL,
    resolved_at       TEXT
);
CREATE INDEX IF NOT EXISTS idx_unresolved_status ON unresolved_skills(status);
"""

# Columns added to tables that may predate them, applied idempotently by migrate() so an
# already-built DB upgrades in place (ALTER TABLE ADD COLUMN is cheap) without a rebuild.
_MIGRATIONS: dict[str, list[tuple[str, str]]] = {
    "unresolved_skills": [
        ("status", "TEXT NOT NULL DEFAULT 'pending'"),
        ("resolution", "TEXT"),
        ("resolved_skill_id", "INTEGER"),
        ("resolved_at", "TEXT"),
    ],
    "skills": [
        ("reuse_level", "TEXT"),   # ESCO reuseLevel; drives the transversal embedding-index filter (D21)
    ],
}


def connect(path: str | Path, *, check_same_thread: bool = True) -> sqlite3.Connection:
    # check_same_thread=False lets a server share one connection across worker threads;
    # callers that do so must serialize access themselves (see app/main.py's lock).
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    migrate(conn)
    conn.commit()


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}


def migrate(conn: sqlite3.Connection) -> None:
    """Add any columns in _MIGRATIONS that an existing table is missing. Idempotent, so it
    is safe to call on every startup; a freshly-created table already has them (no-op)."""
    for table, cols in _MIGRATIONS.items():
        existing = _table_columns(conn, table)
        if not existing:  # table not created yet — SCHEMA will create it with the columns
            continue
        for name, decl in cols:
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
    conn.commit()


# --- writes (used by scripts/import_esco.py) ---

def insert_skill(
    conn: sqlite3.Connection,
    canonical_name: str,
    *,
    category: Optional[str] = None,
    reuse_level: Optional[str] = None,
    esco_uri: Optional[str] = None,
    description: Optional[str] = None,
    source: str = "esco",
) -> int:
    """Insert a skill and its self-alias (the canonical name). Returns the new id."""
    from .text import clean

    cur = conn.execute(
        "INSERT INTO skills(canonical_name, canonical_clean, category, reuse_level, esco_uri, "
        "description, source) VALUES (?,?,?,?,?,?,?)",
        (canonical_name, clean(canonical_name), category, reuse_level, esco_uri, description, source),
    )
    skill_id = int(cur.lastrowid)
    add_alias(conn, skill_id, canonical_name, source="canonical")
    return skill_id


def add_alias(conn: sqlite3.Connection, skill_id: int, alias: str, *, source: str) -> None:
    nk, sk = keys(alias)
    if not nk:
        return
    conn.execute(
        "INSERT OR IGNORE INTO skill_aliases(skill_id, alias, norm_key, squash_key, source) "
        "VALUES (?,?,?,?,?)",
        (skill_id, alias.strip(), nk, sk, source),
    )


def find_skill_id_by_clean_name(conn: sqlite3.Connection, name: str) -> Optional[int]:
    from .text import clean

    row = conn.execute(
        "SELECT id FROM skills WHERE canonical_clean = ? ORDER BY id LIMIT 1", (clean(name),)
    ).fetchone()
    return int(row["id"]) if row else None


def find_skill_id_by_alias(conn: sqlite3.Connection, alias: str) -> Optional[int]:
    nk, _ = keys(alias)
    if not nk:
        return None
    row = conn.execute(
        "SELECT skill_id FROM skill_aliases WHERE norm_key = ? ORDER BY skill_id LIMIT 1", (nk,)
    ).fetchone()
    return int(row["skill_id"]) if row else None


def find_skill_id_for_canonical(conn: sqlite3.Connection, canonical: str) -> Optional[int]:
    """Find an existing skill to attach a tech-supplement entry to — conservatively.

    Matches only on the *preferred label* (exact clean name), plus ESCO's disambiguation
    pattern "X (computer programming)" / "X (programming language)". Deliberately does NOT
    match on arbitrary alt-labels: ESCO lists tools like "TensorFlow" as alt-labels of
    broad competences (e.g. "computer vision"), and attaching there would merge a specific
    tool into an unrelated concept. See DECISIONS.md D3.
    """
    from .text import clean

    c = clean(canonical)
    if not c:
        return None
    candidates = [c, f"{c} (computer programming", f"{c} (programming language"]
    row = conn.execute(
        "SELECT id FROM skills WHERE canonical_clean IN (?,?,?) ORDER BY id LIMIT 1", candidates
    ).fetchone()
    return int(row["id"]) if row else None


def set_embedding(conn: sqlite3.Connection, skill_id: int, blob: bytes) -> None:
    conn.execute("UPDATE skills SET embedding = ? WHERE id = ?", (blob, skill_id))


def enqueue_unresolved(
    conn: sqlite3.Connection,
    raw: str,
    cleaned: str,
    best_method: Optional[str],
    best_score: Optional[float],
) -> None:
    """Upsert into the review queue keyed by the cleaned string; bump count on repeat."""
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """
        INSERT INTO unresolved_skills(raw, cleaned, best_method, best_score, count, first_seen, last_seen)
        VALUES (?,?,?,?,1,?,?)
        ON CONFLICT(cleaned) DO UPDATE SET
            count       = count + 1,
            last_seen   = excluded.last_seen,
            best_method = CASE WHEN excluded.best_score IS NOT NULL
                               AND (best_score IS NULL OR excluded.best_score > best_score)
                          THEN excluded.best_method ELSE best_method END,
            best_score  = CASE WHEN excluded.best_score IS NOT NULL
                               AND (best_score IS NULL OR excluded.best_score > best_score)
                          THEN excluded.best_score ELSE best_score END
        """,
        (raw, cleaned, best_method, best_score, now, now),
    )
    conn.commit()


# --- unresolved-queue reads/writes for the human-in-the-loop review loop (guide §2 tier 4) ---

def get_unresolved(conn: sqlite3.Connection, cleaned: str) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM unresolved_skills WHERE cleaned = ?", (cleaned,)
    ).fetchone()


def list_unresolved(
    conn: sqlite3.Connection, *, status: str = "pending", limit: int = 50
) -> list[sqlite3.Row]:
    """Review queue, most-frequent first (a string seen often is worth resolving first)."""
    return conn.execute(
        "SELECT * FROM unresolved_skills WHERE status = ? "
        "ORDER BY count DESC, last_seen DESC LIMIT ?",
        (status, limit),
    ).fetchall()


def mark_unresolved(
    conn: sqlite3.Connection,
    cleaned: str,
    *,
    status: str,
    resolution: Optional[str] = None,
    resolved_skill_id: Optional[int] = None,
) -> None:
    """Stamp a queue entry with the reviewer's decision. Kept as an audit trail (the row is
    not deleted) so the queue records how each string was ultimately handled."""
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "UPDATE unresolved_skills SET status = ?, resolution = ?, resolved_skill_id = ?, "
        "resolved_at = ? WHERE cleaned = ?",
        (status, resolution, resolved_skill_id, now, cleaned),
    )
    conn.commit()


def unresolved_status_counts(conn: sqlite3.Connection) -> dict[str, int]:
    rows = conn.execute(
        "SELECT status, COUNT(*) AS n FROM unresolved_skills GROUP BY status"
    ).fetchall()
    return {r["status"]: int(r["n"]) for r in rows}


def counts(conn: sqlite3.Connection) -> dict[str, int]:
    def n(sql: str) -> int:
        return int(conn.execute(sql).fetchone()[0])

    return {
        "skills": n("SELECT COUNT(*) FROM skills"),
        "aliases": n("SELECT COUNT(*) FROM skill_aliases"),
        "with_embedding": n("SELECT COUNT(*) FROM skills WHERE embedding IS NOT NULL"),
        "unresolved": n("SELECT COUNT(*) FROM unresolved_skills"),
    }
