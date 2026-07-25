"""Cascade tier behavior, hermetic: a tiny in-memory vocabulary and a fake embedder,
so no model download or network is needed to test Tier 3."""

import numpy as np
import pytest

from skilldelta_norm import db
from skilldelta_norm.cascade import SkillNormalizer
from skilldelta_norm.models import MatchMethod
from skilldelta_norm.store import SkillIndex

# --- fake embedding space (5-dim unit vectors); dim 4 is an orthogonal "no-match" axis ---
_VECS = {
    "statistics": [1, 0, 0, 0, 0],
    "javascript": [0, 1, 0, 0, 0],
    "java": [0, 0, 1, 0, 0],
    "react": [0, 0, 0, 1, 0],
    "typescript": [0, 1, 0, 0, 0.2],
}


def _unit(v):
    a = np.asarray(v, dtype=np.float32)
    return a / np.linalg.norm(a)


class FakeEmbedder:
    """Maps a query to the fake space by keyword so Tier 3 is deterministic."""

    def encode(self, texts, **_):
        out = []
        for t in texts:
            t = t.lower()
            if "statist" in t or "modeling" in t or "modelling" in t:
                out.append(_unit([1, 0, 0, 0, 0]))
            elif "javascript" in t:
                out.append(_unit([0, 1, 0, 0, 0]))
            else:
                out.append(_unit([0, 0, 0, 0, 1]))  # orthogonal to all skills -> no match
        return np.vstack(out)


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    db.init_schema(c)
    ids = {
        "JavaScript": db.insert_skill(c, "JavaScript", source="tech_supplement"),
        "Java": db.insert_skill(c, "Java", source="tech_supplement"),
        "React": db.insert_skill(c, "React", source="tech_supplement"),
        "TypeScript": db.insert_skill(c, "TypeScript", source="tech_supplement"),
        "Statistics": db.insert_skill(c, "Statistics", source="esco"),
    }
    for a in ["js", "ecmascript", "java script"]:
        db.add_alias(c, ids["JavaScript"], a, source="tech_supplement")
    for a in ["reactjs", "react.js", "react js"]:
        db.add_alias(c, ids["React"], a, source="tech_supplement")
    db.add_alias(c, ids["TypeScript"], "typescript", source="tech_supplement")
    # seed fake embeddings
    for name, sid in ids.items():
        db.set_embedding(c, sid, _unit(_VECS[name.lower()]).tobytes())
    c.commit()
    return c


def _skill_id(conn, name):
    return conn.execute("SELECT id FROM skills WHERE canonical_name=?", (name,)).fetchone()[0]


@pytest.fixture
def norm(conn):
    idx = SkillIndex.load(conn)
    return SkillNormalizer(conn, index=idx, embedder=FakeEmbedder(), enqueue=True)


# --- Tier 1: exact ---

def test_exact_alias(norm):
    r = norm.normalize("JS")
    assert r and r.canonical_name == "JavaScript"
    assert r.method == MatchMethod.EXACT and r.confidence == 1.0


def test_exact_squash_variants(norm):
    for q in ["react.js", "react js", "reactjs", "REACT.JS"]:
        r = norm.normalize(q)
        assert r and r.canonical_name == "React", q


# --- Tier 1b: base_form exact fallback (qualifier-stripped) ---

@pytest.mark.parametrize("raw,expected", [
    ("React 18", "React"),                 # trailing version
    ("React (hooks)", "React"),            # trailing parenthetical
    ("Frameworks: React", "React"),        # leading section label
    ("TypeScript 5.4", "TypeScript"),
])
def test_base_form_fallback_resolves_exact(norm, raw, expected):
    r = norm.normalize(raw)
    assert r and r.canonical_name == expected
    assert r.method == MatchMethod.EXACT and r.confidence == 1.0


# --- Compound guard: a '/'-joined multi-skill string must not collapse to one component ---

def test_compound_not_collapsed_to_component(norm):
    # The fake embedder maps anything containing "javascript" onto the JavaScript axis, so
    # WITHOUT the guard "JavaScript/TypeScript" would wrongly resolve to JavaScript via Tier 3.
    # The compound guard (D23) sends it to unresolved instead — this test is load-bearing.
    assert norm.normalize("JavaScript/TypeScript") is None


def test_compound_exact_alias_still_resolves(conn):
    # Policy is "compound resolves only by an exact alias"; seed one and confirm Tier 1 wins
    # before the guard fires.
    db.add_alias(conn, _skill_id(conn, "TypeScript"), "ts/tsx", source="tech_supplement")
    conn.commit()
    n = SkillNormalizer(conn, index=SkillIndex.load(conn), embedder=FakeEmbedder(), enqueue=False)
    r = n.normalize("ts/tsx")
    assert r and r.canonical_name == "TypeScript" and r.method == MatchMethod.EXACT


# --- Tier 2: fuzzy ---

def test_fuzzy_typo(norm):
    r = norm.normalize("typescrpt")  # one deletion from "typescript" -> ~95 ratio
    assert r and r.canonical_name == "TypeScript"
    assert r.method == MatchMethod.FUZZY and 0.9 <= r.confidence < 1.0


def test_denylist_blocks_dangerous_fuzzy(conn):
    """A denied (java, javascript) pair must not be returned even at high score."""
    idx = SkillIndex.load(conn)
    n = SkillNormalizer(conn, index=idx, embedder=FakeEmbedder(),
                        enable_embedding=False, enqueue=False)
    # Force exact miss + a denied high-score fuzzy candidate.
    js_id = _skill_id(conn, "JavaScript")
    n.index.exact_lookup = lambda *_: None
    n.index.fuzzy_best = lambda _: (js_id, 99.0, "javascript")
    assert n.normalize("java") is None  # blocked -> unresolved


# --- Tier 3: embedding ---

def test_embedding_semantic_match(norm):
    r = norm.normalize("statistical modeling")
    assert r and r.canonical_name == "Statistics"
    assert r.method == MatchMethod.EMBEDDING and r.confidence >= 0.80


# --- Tier 4: unresolved ---

def test_unresolved_enqueued(norm, conn):
    assert norm.normalize("wholly unknown gibberish token") is None
    row = conn.execute("SELECT count FROM unresolved_skills").fetchone()
    assert row is not None and row["count"] >= 1


def test_normalize_many_matches_loop(norm):
    raws = ["JS", "react js", "statistical modeling", "totally unknown xyzzy"]
    batch = norm.normalize_many(raws)
    assert [b.canonical_name if b else None for b in batch] == [
        "JavaScript", "React", "Statistics", None
    ]
