"""The normalization cascade — guide §2.

    normalize(raw) -> NormalizedSkill | None

Runs a raw skill string through four tiers, cheapest first, recording which tier matched
and a confidence score:

    1. exact      clean/squash key hit against canonical names + aliases   (confidence 1.0)
    2. fuzzy      rapidfuzz token_sort_ratio >= threshold, minus a denylist (score/100)
    3. embedding  cosine of sentence-transformer vectors >= threshold       (cosine)
    4. unresolved  -> None, and the string is enqueued for human review

The module exposes both a `SkillNormalizer` (holds the DB connection + index + embedder)
and a free `normalize()` that uses a lazily-built default instance, matching the guide.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Optional, Sequence

from . import config, db
from .denylist import is_denied
from .models import MatchMethod, NormalizedSkill
from .store import SkillIndex
from .text import base_form, clean, is_compound, keys

log = logging.getLogger("skilldelta_norm")


class SkillNormalizer:
    def __init__(
        self,
        conn: Optional[sqlite3.Connection] = None,
        *,
        index: Optional[SkillIndex] = None,
        embedder=None,
        fuzzy_threshold: float = config.FUZZY_THRESHOLD,
        embed_threshold: float = config.EMBED_THRESHOLD,
        enable_embedding: bool = True,
        enqueue: bool = True,
    ):
        self.conn = conn or db.connect(config.DB_PATH)
        self.index = index if index is not None else SkillIndex.load(self.conn)
        self.embedder = embedder  # injectable; if None, built lazily on first use
        self.fuzzy_threshold = fuzzy_threshold
        self.embed_threshold = embed_threshold
        # Tier 3 is only possible if we actually have canonical embeddings loaded.
        self.enable_embedding = enable_embedding and self.index.has_embeddings
        self.enqueue = enqueue

    # --- public API ---

    def normalize(self, raw: str) -> Optional[NormalizedSkill]:
        clean_key, squash_key = keys(raw)
        if not clean_key:
            return None

        # Tier 1 — exact
        hit = self.index.exact_lookup(clean_key, squash_key)
        if hit:
            return self._result(hit[0], MatchMethod.EXACT, 1.0, raw, hit[1])

        # Tier 1b — exact on the qualifier-stripped base form ("Python (advanced)" -> "python",
        # "React 18" -> "react", "Languages: Java" -> "java"). Only on an exact miss.
        base_hit = self._base_form_exact(raw, clean_key)
        if base_hit:
            return self._result(base_hit[0], MatchMethod.EXACT, 1.0, raw, base_hit[1])

        # Compound guard — a multi-skill string ("HTML/CSS", "AWS/GCP/Azure") names more than
        # one skill. It resolves only if it is itself an exact alias (e.g. "CI/CD", handled
        # above); otherwise the fuzzy/embedding tiers would collapse it to one arbitrary
        # component ("HTML/CSS" -> HTML), a silently-wrong match. Splitting is the extraction
        # layer's job, so send it straight to unresolved. See DECISIONS.md D23.
        if is_compound(clean_key):
            self._enqueue(raw, clean_key, None, None)
            return None

        # Tier 2 — fuzzy (best candidate, then apply threshold + denylist)
        fuzzy = self.index.fuzzy_best(clean_key)
        if fuzzy and fuzzy[1] >= self.fuzzy_threshold and not is_denied(clean_key, clean(fuzzy[2])):
            return self._result(fuzzy[0], MatchMethod.FUZZY, fuzzy[1] / 100.0, raw, fuzzy[2])

        # Tier 3 — embedding
        embed = None
        if self.enable_embedding:
            vec = self._embed([clean_key])
            if vec is not None:
                embed = self.index.embedding_best(vec[0])
                if embed and embed[1] >= self.embed_threshold:
                    name = self.index.meta[embed[0]].canonical_name
                    # The denylist guards Tier 3 too: the semantic tier can also produce a
                    # confidently-wrong near-pair (e.g. java->javascript), and 0.55 is a
                    # loose cutoff. Closes the DECISIONS.md D10 caveat.
                    if not is_denied(clean_key, clean(name)):
                        return self._result(embed[0], MatchMethod.EMBEDDING, embed[1], raw, name)

        # Tier 4 — unresolved
        self._enqueue(raw, clean_key, fuzzy, embed)
        return None

    def normalize_many(self, raws: Sequence[str]) -> list[Optional[NormalizedSkill]]:
        """Batched variant: exact+fuzzy per item, then a single embedding batch for the
        remaining misses. Same results as calling normalize() in a loop, but far fewer
        model invocations."""
        results: list[Optional[NormalizedSkill]] = [None] * len(raws)
        pending: list[tuple[int, str, str, object]] = []  # (i, raw, clean_key, fuzzy_best)

        for i, raw in enumerate(raws):
            clean_key, squash_key = keys(raw)
            if not clean_key:
                continue
            hit = self.index.exact_lookup(clean_key, squash_key)
            if hit:
                results[i] = self._result(hit[0], MatchMethod.EXACT, 1.0, raw, hit[1])
                continue
            base_hit = self._base_form_exact(raw, clean_key)
            if base_hit:
                results[i] = self._result(base_hit[0], MatchMethod.EXACT, 1.0, raw, base_hit[1])
                continue
            if is_compound(clean_key):        # multi-skill compound -> unresolved (see normalize())
                self._enqueue(raw, clean_key, None, None)
                continue
            fuzzy = self.index.fuzzy_best(clean_key)
            if fuzzy and fuzzy[1] >= self.fuzzy_threshold and not is_denied(clean_key, clean(fuzzy[2])):
                results[i] = self._result(fuzzy[0], MatchMethod.FUZZY, fuzzy[1] / 100.0, raw, fuzzy[2])
                continue
            pending.append((i, raw, clean_key, fuzzy))

        if not pending:
            return results

        vecs = self._embed([p[2] for p in pending]) if self.enable_embedding else None
        for k, (i, raw, clean_key, fuzzy) in enumerate(pending):
            embed = None
            if vecs is not None:
                embed = self.index.embedding_best(vecs[k])
                if embed and embed[1] >= self.embed_threshold:
                    name = self.index.meta[embed[0]].canonical_name
                    if not is_denied(clean_key, clean(name)):  # guard Tier 3 (see normalize())
                        results[i] = self._result(embed[0], MatchMethod.EMBEDDING, embed[1], raw, name)
                        continue
            self._enqueue(raw, clean_key, fuzzy, embed)
        return results

    # --- internals ---

    def _base_form_exact(self, raw: str, clean_key: str):
        """Exact-lookup the qualifier-stripped base form of ``raw``; None if it doesn't differ
        or doesn't hit. Applied to the raw string (before clean() trims edge parens)."""
        bk, bs = keys(base_form(raw))
        if bk and bk != clean_key:
            return self.index.exact_lookup(bk, bs)
        return None

    def _result(self, skill_id: int, method: MatchMethod, confidence: float,
                raw: str, matched_on: str) -> NormalizedSkill:
        m = self.index.meta[skill_id]
        return NormalizedSkill(
            skill_id=skill_id,
            canonical_name=m.canonical_name,
            method=method,
            confidence=round(float(confidence), 4),
            raw=raw,
            matched_on=matched_on,
            category=m.category,
            esco_uri=m.esco_uri,
        )

    def _embed(self, texts):
        """Encode texts, disabling Tier 3 for the rest of the run if the model can't load."""
        try:
            if self.embedder is None:
                from .embeddings import get_embedder

                self.embedder = get_embedder()
            return self.embedder.encode(texts)
        except Exception as exc:  # torch/model missing, download failure, etc.
            log.warning("Tier 3 disabled — embedding model unavailable: %s", exc)
            self.enable_embedding = False
            return None

    def _enqueue(self, raw, clean_key, fuzzy, embed):
        if not self.enqueue:
            return
        # Record the nearest miss (whichever tier scored higher) for reviewer context.
        best_method, best_score = None, None
        if fuzzy is not None:
            best_method, best_score = "fuzzy", fuzzy[1] / 100.0
        if embed is not None and (best_score is None or embed[1] > best_score):
            best_method, best_score = "embedding", embed[1]
        db.enqueue_unresolved(self.conn, raw, clean_key, best_method, best_score)


# --- module-level convenience (the guide's free function) ---

_default: Optional[SkillNormalizer] = None


def get_default_normalizer() -> SkillNormalizer:
    global _default
    if _default is None:
        _default = SkillNormalizer()
    return _default


def normalize(raw: str) -> Optional[NormalizedSkill]:
    """`normalize(raw) -> NormalizedSkill | None` backed by a lazy default instance."""
    return get_default_normalizer().normalize(raw)
