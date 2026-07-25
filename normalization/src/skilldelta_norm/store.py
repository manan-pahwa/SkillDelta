"""In-memory index built from the SQLite vocabulary.

Loaded once at startup, it holds the three lookup structures the cascade needs:

* exact dicts (clean-key and squash-key -> skill) for Tier 1,
* a flat list of alias keys for rapidfuzz to scan in Tier 2,
* a (N x D) unit-vector matrix + parallel skill-id array for the Tier 3 cosine.

The lookups return the *best* candidate unconditionally (no thresholding); the cascade
decides what clears threshold. That lets the cascade log near-misses to the unresolved
queue for review.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Optional

import numpy as np
from rapidfuzz import fuzz, process


@dataclass(frozen=True)
class SkillMeta:
    id: int
    canonical_name: str
    category: Optional[str]
    esco_uri: Optional[str]


class SkillIndex:
    def __init__(
        self,
        meta: dict[int, SkillMeta],
        exact_clean: dict[str, tuple[int, str]],
        exact_squash: dict[str, tuple[int, str]],
        alias_keys: list[str],
        alias_texts: list[str],
        alias_skill_ids: list[int],
        emb_matrix: Optional[np.ndarray],
        emb_ids: Optional[np.ndarray],
    ):
        self.meta = meta
        self.exact_clean = exact_clean
        self.exact_squash = exact_squash
        self.alias_keys = alias_keys
        self.alias_texts = alias_texts
        self.alias_skill_ids = alias_skill_ids
        self.emb_matrix = emb_matrix
        self.emb_ids = emb_ids

    # --- construction ---

    @classmethod
    def load(cls, conn: sqlite3.Connection) -> "SkillIndex":
        meta: dict[int, SkillMeta] = {}
        for r in conn.execute("SELECT id, canonical_name, category, esco_uri FROM skills"):
            meta[int(r["id"])] = SkillMeta(int(r["id"]), r["canonical_name"], r["category"], r["esco_uri"])

        exact_clean: dict[str, tuple[int, str]] = {}
        exact_squash: dict[str, tuple[int, str]] = {}
        alias_keys: list[str] = []
        alias_texts: list[str] = []
        alias_skill_ids: list[int] = []

        # Priority order so the exact dicts resolve collisions deterministically. The
        # curated tech supplement wins first: it is the deliberate correction layer for
        # tech terms, so "spark" -> Apache Spark beats an obscure ESCO "SPARK" label.
        # Then canonical (preferred) labels, then generic ESCO alt-labels. See DECISIONS D9.
        rows = conn.execute(
            """
            SELECT skill_id, alias, norm_key, squash_key, source FROM skill_aliases
            ORDER BY CASE source WHEN 'tech_supplement' THEN 0 WHEN 'canonical' THEN 1 ELSE 2 END,
                     skill_id
            """
        )
        for r in rows:
            sid = int(r["skill_id"])
            nk, sk, alias = r["norm_key"], r["squash_key"], r["alias"]
            exact_clean.setdefault(nk, (sid, alias))
            if sk:
                exact_squash.setdefault(sk, (sid, alias))
            alias_keys.append(nk)
            alias_texts.append(alias)
            alias_skill_ids.append(sid)

        emb_matrix, emb_ids = cls._load_embeddings(conn)
        return cls(meta, exact_clean, exact_squash, alias_keys, alias_texts,
                   alias_skill_ids, emb_matrix, emb_ids)

    @staticmethod
    def _load_embeddings(conn: sqlite3.Connection):
        # Exclude ESCO *transversal* skills (soft/general competences like "show determination",
        # "work in a team") from the semantic search matrix, so the embedding tier can never
        # land a tech resume string on one — regardless of the input. Exact/alias lookups are
        # left unfiltered (if someone writes such a label verbatim it still resolves). The
        # vectors stay in the DB, so this is reversible and needs no re-embed. See DECISIONS D21.
        ids: list[int] = []
        vecs: list[np.ndarray] = []
        rows = conn.execute(
            "SELECT id, embedding FROM skills "
            "WHERE embedding IS NOT NULL AND (reuse_level IS NULL OR reuse_level != 'transversal')"
        )
        for r in rows:
            ids.append(int(r["id"]))
            vecs.append(np.frombuffer(r["embedding"], dtype=np.float32))
        if not vecs:
            return None, None
        return np.vstack(vecs), np.asarray(ids, dtype=np.int64)

    # --- lookups ---

    def exact_lookup(self, clean_key: str, squash_key: str) -> Optional[tuple[int, str]]:
        return self.exact_clean.get(clean_key) or self.exact_squash.get(squash_key)

    def fuzzy_best(self, clean_key: str) -> Optional[tuple[int, float, str]]:
        """Top alias by token_sort_ratio (0..100), regardless of threshold."""
        if not self.alias_keys:
            return None
        match = process.extractOne(clean_key, self.alias_keys, scorer=fuzz.token_sort_ratio)
        if match is None:
            return None
        _choice, score, idx = match
        return self.alias_skill_ids[idx], float(score), self.alias_texts[idx]

    def embedding_best(self, vec: np.ndarray) -> Optional[tuple[int, float]]:
        """Nearest canonical skill by cosine (matrix rows and vec are unit vectors)."""
        if self.emb_matrix is None or self.emb_matrix.shape[0] == 0:
            return None
        sims = self.emb_matrix @ vec.astype(np.float32)
        i = int(np.argmax(sims))
        return int(self.emb_ids[i]), float(sims[i])

    @property
    def has_embeddings(self) -> bool:
        return self.emb_matrix is not None and self.emb_matrix.shape[0] > 0

    # --- live mutation (used by the review loop so a resolution takes effect without a
    #     restart; a long-running server holds one index and must see the change now) ---

    def add_alias_live(self, skill_id: int, alias_text: str) -> None:
        """Register a new alias in the in-memory structures.

        A reviewer's chosen mapping is authoritative, so it *overwrites* any existing exact
        key (unlike load(), which uses setdefault to honour import-time source priority).
        In practice the string was unresolved, so no exact key existed anyway.
        """
        from .text import keys

        nk, sk = keys(alias_text)
        if not nk:
            return
        self.exact_clean[nk] = (skill_id, alias_text)
        if sk:
            self.exact_squash[sk] = (skill_id, alias_text)
        self.alias_keys.append(nk)
        self.alias_texts.append(alias_text)
        self.alias_skill_ids.append(skill_id)

    def add_skill_live(self, meta: SkillMeta, embedding: Optional[np.ndarray] = None) -> None:
        """Register a newly-created skill (and optionally its embedding) in memory."""
        self.meta[meta.id] = meta
        if embedding is None:
            return
        vec = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        if self.emb_matrix is None or self.emb_matrix.shape[0] == 0:
            self.emb_matrix = vec
            self.emb_ids = np.asarray([meta.id], dtype=np.int64)
        else:
            self.emb_matrix = np.vstack([self.emb_matrix, vec])
            self.emb_ids = np.append(self.emb_ids, np.int64(meta.id))
