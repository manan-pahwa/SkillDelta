"""The tier-4 human-in-the-loop review loop, hermetically.

Covers: the three resolvers (alias / new_skill / reject), their audit-trail stamps, the
error guards, live in-memory index updates so a resolution takes effect without a restart,
the idempotent schema migration, and the denylist guarding the embedding tier (D10)."""

import numpy as np
import pytest

from skilldelta_norm import db, review
from skilldelta_norm.cascade import SkillNormalizer
from skilldelta_norm.models import MatchMethod
from skilldelta_norm.store import SkillIndex

# --- fake 4-dim embedding space; dim 3 is an orthogonal "no-match" axis ---
_JS = [1, 0, 0, 0]        # javascript / java both land here (a denied near-pair)
_FF = [0, 1, 0, 0]        # ffmpeg / "video transcoding"
_NO = [0, 0, 0, 1]        # everything else -> no match


def _unit(v):
    a = np.asarray(v, dtype=np.float32)
    return a / np.linalg.norm(a)


class FakeEmbedder:
    def encode(self, texts, **_):
        out = []
        for t in texts:
            t = t.lower()
            if "ffmpeg" in t or "transcod" in t:
                out.append(_unit(_FF))
            elif "javascript" in t or t == "java":
                out.append(_unit(_JS))
            else:
                out.append(_unit(_NO))
        return np.vstack(out)


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    db.init_schema(c)
    js = db.insert_skill(c, "JavaScript", category="tech", source="tech_supplement")
    db.add_alias(c, js, "js", source="tech_supplement")
    db.set_embedding(c, js, _unit(_JS).tobytes())  # one embedding -> Tier 3 is enabled
    c.commit()
    return c


@pytest.fixture
def idx(conn):
    return SkillIndex.load(conn)


def _norm(conn, idx, **kw):
    kw.setdefault("enqueue", True)
    return SkillNormalizer(conn, index=idx, embedder=FakeEmbedder(), **kw)


def _enqueue(conn, raw):
    from skilldelta_norm.text import clean
    db.enqueue_unresolved(conn, raw, clean(raw), None, None)


# --- resolve as alias -------------------------------------------------------

def test_resolve_as_alias_persists_and_updates_index(conn, idx):
    js = db.find_skill_id_by_clean_name(conn, "JavaScript")
    _enqueue(conn, "ecmascript 2020")
    out = review.resolve_as_alias(conn, "ecmascript 2020", js, index=idx)

    assert out["skill_id"] == js and out["canonical_name"] == "JavaScript"
    row = db.get_unresolved(conn, "ecmascript 2020")
    assert row["status"] == "resolved" and row["resolution"] == "alias"
    assert row["resolved_skill_id"] == js and row["resolved_at"]
    # live index: the string now resolves exactly, no restart needed
    n = _norm(conn, idx)
    r = n.normalize("ecmascript 2020")
    assert r and r.skill_id == js and r.method == MatchMethod.EXACT


def test_resolve_as_alias_rejects_unknown_target(conn, idx):
    _enqueue(conn, "somestring")
    with pytest.raises(review.ReviewError):
        review.resolve_as_alias(conn, "somestring", 9999, index=idx)


# --- resolve as new skill ---------------------------------------------------

def test_resolve_as_new_skill_makes_a_tier3_target(conn, idx):
    _enqueue(conn, "ffmpeg")
    out = review.resolve_as_new_skill(
        conn, "ffmpeg", "FFmpeg", index=idx, embedder=FakeEmbedder()
    )
    assert out["embedded"] is True
    new_id = out["skill_id"]
    row = db.get_unresolved(conn, "ffmpeg")
    assert row["status"] == "resolved" and row["resolution"] == "new_skill"

    n = _norm(conn, idx)
    # exact via the new alias...
    assert n.normalize("ffmpeg").skill_id == new_id
    # ...and the new skill is now a *target* of the embedding tier (add_skill_live matrix append)
    r = n.normalize("video transcoding")
    assert r and r.skill_id == new_id and r.method == MatchMethod.EMBEDDING


def test_new_skill_without_embedder_matches_exactly_only(conn, idx):
    _enqueue(conn, "langchain")
    out = review.resolve_as_new_skill(conn, "langchain", "LangChain", index=idx)
    assert out["embedded"] is False
    n = _norm(conn, idx)
    assert n.normalize("langchain").canonical_name == "LangChain"


def test_new_skill_conflict_is_rejected(conn, idx):
    _enqueue(conn, "java script")
    with pytest.raises(review.ReviewError, match="already exists"):
        review.resolve_as_new_skill(conn, "java script", "JavaScript", index=idx)


# --- reject + guards --------------------------------------------------------

def test_reject_marks_junk(conn):
    _enqueue(conn, "asdfqwer")
    review.reject(conn, "asdfqwer")
    row = db.get_unresolved(conn, "asdfqwer")
    assert row["status"] == "rejected" and row["resolution"] == "junk"


def test_double_resolution_is_blocked(conn, idx):
    js = db.find_skill_id_by_clean_name(conn, "JavaScript")
    _enqueue(conn, "es2020")
    review.resolve_as_alias(conn, "es2020", js, index=idx)
    with pytest.raises(review.ReviewError, match="already resolved"):
        review.resolve_as_alias(conn, "es2020", js, index=idx)


def test_resolve_unknown_entry(conn):
    with pytest.raises(review.ReviewError, match="no unresolved entry"):
        review.reject(conn, "never-enqueued")


def test_stats_counts(conn, idx):
    js = db.find_skill_id_by_clean_name(conn, "JavaScript")
    for s in ["a", "b", "c"]:
        _enqueue(conn, s)
    review.resolve_as_alias(conn, "a", js, index=idx)
    review.reject(conn, "b")
    assert review.stats(conn) == {"pending": 1, "resolved": 1, "rejected": 1, "total": 3}


# --- schema migration -------------------------------------------------------

def test_migrate_adds_columns_to_old_table_and_is_idempotent():
    c = db.connect(":memory:")
    # an old-shape queue table, predating the resolution columns
    c.executescript(
        "CREATE TABLE unresolved_skills (id INTEGER PRIMARY KEY, raw TEXT, "
        "cleaned TEXT UNIQUE, best_method TEXT, best_score REAL, count INTEGER, "
        "first_seen TEXT, last_seen TEXT);"
    )
    c.commit()
    db.migrate(c)
    cols = db._table_columns(c, "unresolved_skills")
    assert {"status", "resolution", "resolved_skill_id", "resolved_at"} <= cols
    db.migrate(c)  # second call is a no-op, must not raise
    assert db._table_columns(c, "unresolved_skills") == cols


# --- denylist guards the embedding tier (DECISIONS.md D10) ------------------

def test_denylist_blocks_embedding_near_pair(conn, idx):
    """'java' embeds nearest to JavaScript (cosine 1.0), but the java<->javascript pair is
    denied, so the embedding tier must refuse it and the string goes unresolved."""
    n = _norm(conn, idx, enqueue=False)
    assert n.normalize("java") is None


def test_embedding_matches_when_not_denied(conn, idx, monkeypatch):
    """Same path, denylist neutralised -> the embedding tier *does* return JavaScript,
    proving the guard (not some other filter) is what blocked it above."""
    import skilldelta_norm.cascade as cascade
    monkeypatch.setattr(cascade, "is_denied", lambda a, b: False)
    n = _norm(conn, idx, enqueue=False)
    r = n.normalize("java")
    assert r and r.canonical_name == "JavaScript" and r.method == MatchMethod.EMBEDDING
