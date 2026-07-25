import numpy as np

from skilldelta_norm import db
from skilldelta_norm.indexing import build_embeddings


def _mem():
    conn = db.connect(":memory:")
    db.init_schema(conn)
    return conn


class _FakeEmbedder:
    """Deterministic 3-dim vectors; no torch. Records how many texts it was asked to embed."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts, **_):
        self.calls += len(texts)
        return np.tile(np.asarray([1, 0, 0], dtype=np.float32), (len(texts), 1))


def test_insert_skill_creates_self_alias():
    conn = _mem()
    sid = db.insert_skill(conn, "Python", category="pl", esco_uri="uri", source="tech_supplement")
    db.add_alias(conn, sid, "py", source="tech_supplement")
    conn.commit()
    n = db.counts(conn)
    assert n["skills"] == 1
    assert n["aliases"] == 2  # canonical "Python" + "py"


def test_add_alias_dedupes_by_norm_key():
    conn = _mem()
    sid = db.insert_skill(conn, "JavaScript", source="tech_supplement")
    db.add_alias(conn, sid, "JavaScript", source="tech_supplement")  # same norm_key as canonical
    db.add_alias(conn, sid, "js", source="tech_supplement")
    conn.commit()
    assert db.counts(conn)["aliases"] == 2  # canonical + js (duplicate ignored)


def test_unresolved_upsert_bumps_count_and_keeps_best():
    conn = _mem()
    db.enqueue_unresolved(conn, "Frobnicate", "frobnicate", "fuzzy", 0.50)
    db.enqueue_unresolved(conn, "frobnicate!!", "frobnicate", "embedding", 0.70)
    row = conn.execute(
        "SELECT count, best_method, best_score FROM unresolved_skills WHERE cleaned='frobnicate'"
    ).fetchone()
    assert row["count"] == 2
    assert row["best_method"] == "embedding"
    assert abs(row["best_score"] - 0.70) < 1e-6


def test_build_embeddings_missing_only_backfills():
    conn = _mem()
    a = db.insert_skill(conn, "Python", source="esco")
    b = db.insert_skill(conn, "LangChain", source="manual")  # e.g. added via the review loop
    db.set_embedding(conn, a, np.asarray([0, 1, 0], dtype=np.float32).tobytes())
    conn.commit()

    emb = _FakeEmbedder()
    n = build_embeddings(conn, embedder=emb, missing_only=True, show_progress=False)
    assert n == 1 and emb.calls == 1                      # only the un-embedded skill
    assert db.counts(conn)["with_embedding"] == 2          # both now have a vector
    # the pre-existing embedding was left untouched (not re-encoded)
    got = np.frombuffer(
        conn.execute("SELECT embedding FROM skills WHERE id=?", (a,)).fetchone()["embedding"],
        dtype=np.float32,
    )
    assert list(got) == [0, 1, 0]


def test_find_for_canonical_exact_and_disambiguation():
    conn = _mem()
    py = db.insert_skill(conn, "Python (computer programming)", source="esco")
    js = db.insert_skill(conn, "JavaScript", source="esco")
    conn.commit()
    assert db.find_skill_id_for_canonical(conn, "Python") == py       # disambiguation suffix
    assert db.find_skill_id_for_canonical(conn, "JavaScript") == js    # exact preferred label
    assert db.find_skill_id_for_canonical(conn, "Nonexistent Skill") is None
