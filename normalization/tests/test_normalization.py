"""Part 1 of the normalization test spec (.docs/normalization-tests-and-evals.md).

Unit tests that verify the *machinery* deterministically — cleaning, and each cascade tier —
against a small ~25-skill fixture taxonomy (NOT the full ESCO import), so failures are
readable. Tier 3 runs behind a fake embedder for determinism; the semantic-correctness tests
that need the real 420 MB model are marked `@pytest.mark.embedding` and are deselected from
the fast run by `addopts = -m 'not embedding'` (run them with `pytest -m embedding`).

Interface note: the implementation's `normalize()` returns a `NormalizedSkill` whose `method`
is a `MatchMethod` enum; the spec writes bare strings, so tests compare `.method.value`.
"""

import numpy as np
import pytest

from skilldelta_norm import config, db
from skilldelta_norm.cascade import SkillNormalizer
from skilldelta_norm.denylist import _DENY_PAIRS
from skilldelta_norm.store import SkillIndex
from skilldelta_norm.text import clean

# Every denied pair, both orderings, as (query, forced_partner) — for the load-bearing tests.
_DENY_ORDERED = sorted({(a, b) for pair in _DENY_PAIRS for a, b in (tuple(pair), tuple(pair)[::-1])})

# --- fixture taxonomy: the spec's suggested ~25 skills, with realistic aliases ------------
# (canonical, [aliases], has_fake_embedding_on_axis)
_TAXONOMY = [
    ("JavaScript",  ["js", "ecmascript", "java script"], "js"),
    ("Java",        [],                                    None),
    ("TypeScript",  ["ts"],                                None),
    ("Python",      ["py"],                                "py"),
    ("R",           [],                                    None),
    ("Go",          ["golang"],                            None),
    ("C",           [],                                    None),
    ("C++",         ["cpp"],                               None),
    ("C#",          ["csharp"],                            None),
    (".NET",        ["dotnet"],                            None),
    ("React",       ["reactjs", "react.js", "react js"],   None),
    ("Node.js",     ["node", "nodejs", "node js"],         None),
    ("SQL",         [],                                    None),
    ("PostgreSQL",  ["postgres", "psql"],                  None),
    ("MySQL",       [],                                    None),
    ("Machine Learning", ["ml"],                           None),
    ("Deep Learning",    ["dl"],                           "deep"),
    ("Statistics",  ["stats"],                             "stat"),
    ("AWS",         ["amazon web services"],               None),
    ("Docker",      [],                                    None),
    ("Kubernetes",  ["k8s"],                               None),
    ("Git",         [],                                    None),
    ("HTML",        ["html5"],                             None),
    ("CSS",         ["css3"],                              None),
    ("Excel",       ["ms excel", "microsoft excel"],       None),
    ("scikit-learn", ["sklearn", "scikit learn"],          None),
]

# Fake 5-dim embedding space; axis 4 is an orthogonal "no-match" axis carrying no skill.
_AXES = {"py": 0, "stat": 1, "js": 2, "deep": 3}


def _unit(v):
    a = np.asarray(v, dtype=np.float32)
    return a / np.linalg.norm(a)


def _axis_vec(i):
    v = np.zeros(5, dtype=np.float32)
    v[i] = 1.0
    return v


class FakeEmbedder:
    """Deterministic keyword→vector map so Tier 3 is testable without the real model."""

    def encode(self, texts, **_):
        out = []
        for t in texts:
            t = t.lower()
            if t == "some-variant":                       # crafted cosine 0.8 with Statistics
                out.append(_unit(0.6 * _axis_vec(0) + 0.8 * _axis_vec(1)))
            elif "pyth" in t:
                out.append(_unit(_axis_vec(0)))
            elif "statist" in t or "modeling" in t or "modelling" in t:
                out.append(_unit(_axis_vec(1)))
            elif "javascript" in t:
                out.append(_unit(_axis_vec(2)))
            elif "deep" in t or "neural" in t:
                out.append(_unit(_axis_vec(3)))
            else:
                out.append(_unit(_axis_vec(4)))           # orthogonal to every skill -> no match
        return np.vstack(out)


@pytest.fixture(scope="module")
def conn():
    c = db.connect(":memory:")
    db.init_schema(c)
    for canonical, aliases, axis in _TAXONOMY:
        sid = db.insert_skill(c, canonical, source="tech_supplement")
        for a in aliases:
            db.add_alias(c, sid, a, source="tech_supplement")
        if axis is not None:
            db.set_embedding(c, sid, _unit(_axis_vec(_AXES[axis])).tobytes())
    c.commit()
    return c


@pytest.fixture
def norm(conn):
    idx = SkillIndex.load(conn)
    return SkillNormalizer(conn, index=idx, embedder=FakeEmbedder(), enqueue=True)


@pytest.fixture
def nz(norm):
    """The bare `normalize(raw)` the spec's pseudocode calls."""
    return norm.normalize


# =========================================================================================
# 1.1 Cleaning / preprocessing
# =========================================================================================

class TestCleaning:
    def test_case_folding(self):
        assert clean("PYTHON") == clean("python")

    def test_whitespace_collapse(self):
        assert clean("  node   js ") == clean("node js")

    def test_punctuation_strip(self):
        assert clean("react.js,") == clean("react.js")          # trailing punct only

    def test_preserves_meaningful_symbols(self):
        assert clean("C++") != clean("C")                       # '+' is semantic
        assert clean("C#") != clean("C++")

    def test_dot_suffix_handling(self, nz):
        assert nz("react.js").skill_id == nz("reactjs").skill_id

    def test_empty_and_whitespace_input(self, nz):
        assert nz("") is None
        assert nz("   ") is None

    def test_unicode_input(self, nz):
        assert nz("Pythön") is not None                         # resolves via embedding, not crash


# =========================================================================================
# 1.2 Exact tier
# =========================================================================================

class TestExactTier:
    def test_canonical_name_hits(self, nz):
        r = nz("JavaScript")
        assert (r.method.value, r.confidence) == ("exact", 1.0)

    def test_alias_hits(self, nz):
        assert nz("JS").canonical_name == "JavaScript"
        assert nz("ECMAScript").canonical_name == "JavaScript"

    def test_exact_beats_fuzzy(self, nz):
        assert nz("sklearn").method.value == "exact"            # 'sklearn' seeded as an alias

    def test_single_letter_skills(self, nz):
        assert nz("R").canonical_name == "R"
        assert nz("Go").canonical_name == "Go"


# =========================================================================================
# 1.3 Fuzzy tier
# =========================================================================================

class TestFuzzyTier:
    def test_typo_resolves(self, nz):
        # 'javascrpt' scores 94.7 token_sort (>=92); the spec's 'javascirpt' is 90.0 and would
        # (correctly) fall through — threshold calibration is pinned in the eval, not here.
        r = nz("javascrpt")
        assert r.canonical_name == "JavaScript" and r.method.value == "fuzzy"

    def test_typo_kubernetes(self, nz):
        r = nz("kubernets")
        assert r.canonical_name == "Kubernetes" and r.method.value == "fuzzy"

    def test_word_order(self, nz):
        assert nz("js node").canonical_name == "Node.js"

    def test_threshold_respected(self, nz):
        r = nz("Jxvxscrxpt")                                    # token_sort 70 -> below fuzzy
        assert r is None or r.method.value == "embedding"

    def test_denylist_java_javascript(self, nz):
        assert nz("Java").canonical_name == "Java"              # exact, never fuzzy
        r = nz("Javas")                                         # 88.9 vs java, 66.7 vs javascript
        assert r is None or r.canonical_name != "JavaScript"

    @pytest.mark.parametrize("raw,must_not_be", [
        ("C++", "C#"), ("MySQL", "SQL"), ("TypeScript", "JavaScript"),
    ])
    def test_denylist_pairs(self, nz, raw, must_not_be):
        r = nz(raw)
        assert r is None or r.canonical_name != must_not_be or r.canonical_name == raw


# =========================================================================================
# 1.4 Embedding tier
# =========================================================================================

class TestEmbeddingTier:
    def test_semantic_variant_fake(self, nz):
        r = nz("statistical modelling")                         # fake embedder -> Statistics axis
        assert r.canonical_name == "Statistics" and r.method.value == "embedding"

    def test_threshold_rejection(self, nz):
        assert nz("underwater basket weaving") is None          # orthogonal -> below threshold

    def test_confidence_is_cosine(self, nz):
        r = nz("some-variant")                                  # crafted cosine 0.8 with Statistics
        assert r.method.value == "embedding"
        assert 0.0 <= r.confidence <= 1.0
        assert r.confidence == pytest.approx(0.8, abs=1e-3)

    @pytest.mark.embedding
    def test_semantic_variant_real_model(self):
        """Opt-in (`pytest -m embedding`): the real model against the full production DB."""
        if not config.DB_PATH.exists():
            pytest.skip("production DB not built")
        n = SkillNormalizer(db.connect(config.DB_PATH), enqueue=False)
        if not n.index.has_embeddings:
            pytest.skip("no embeddings in production DB")
        r = n.normalize("statistical modelling")
        # Against the full ESCO taxonomy this lands on a statistics-family competence
        # (observed: "apply statistical analysis techniques") — assert the tier and the
        # semantic family, not one exact ESCO row, which is taxonomy-version-dependent.
        assert r is not None and r.method.value == "embedding"
        assert "statistic" in clean(r.canonical_name)


# =========================================================================================
# 1.5 Unresolved queue & bookkeeping
# =========================================================================================

class TestUnresolved:
    def _rows(self, conn, cleaned):
        return conn.execute(
            "SELECT count FROM unresolved_skills WHERE cleaned=?", (cleaned,)
        ).fetchall()

    def test_unmatched_string_enqueued(self, norm):
        assert norm.normalize("flurbotron") is None
        assert self._rows(norm.conn, "flurbotron")

    def test_enqueue_deduplicates(self, norm):
        norm.normalize("wibblewobble")
        norm.normalize("wibblewobble")
        rows = self._rows(norm.conn, "wibblewobble")
        assert len(rows) == 1 and rows[0]["count"] == 2         # one row, occurrence counter bumped

    def test_method_and_confidence_always_recorded(self, nz):
        for raw in ["JavaScript", "javascrpt", "statistical modelling"]:
            r = nz(raw)
            assert r.method.value in {"exact", "fuzzy", "embedding"} and r.confidence > 0

    def test_idempotent(self, nz):
        assert nz("JS") == nz("JS")                             # same input, same output


# =========================================================================================
# 1.6 Batch behavior — order preservation + one embedding call for the whole batch
# =========================================================================================

class TestBatch:
    def test_order_preserved_and_no_cross_contamination(self, norm):
        raws = ["JS", "kubernets", "statistical modelling", "flurbotron", "React"]
        out = norm.normalize_many(raws)
        got = [r.canonical_name if r else None for r in out]
        assert got == ["JavaScript", "Kubernetes", "Statistics", None, "React"]

    def test_single_embedding_call_for_batch(self, conn):
        """Performance contract: the batch path encodes the misses in ONE call, not N."""
        class CountingEmbedder(FakeEmbedder):
            calls = 0
            def encode(self, texts, **kw):
                CountingEmbedder.calls += 1
                return super().encode(texts, **kw)

        emb = CountingEmbedder()
        n = SkillNormalizer(conn, index=SkillIndex.load(conn), embedder=emb, enqueue=False)
        # three exact hits + two embedding-tier misses -> exactly one encode() call
        n.normalize_many(["JS", "React", "Git", "statistical modelling", "some-variant"])
        assert CountingEmbedder.calls == 1


# =========================================================================================
# Denylist is LOAD-BEARING (T4): forcing a denied partner as the top fuzzy/embedding
# candidate must be rejected. Deleting the denylist makes these fail — that's the point.
# =========================================================================================

class TestDenylistLoadBearing:
    def _one_skill(self, name, *, embed=False):
        c = db.connect(":memory:")
        db.init_schema(c)
        sid = db.insert_skill(c, name, source="tech_supplement")
        if embed:
            db.set_embedding(c, sid, _unit(_axis_vec(0)).tobytes())  # any vector -> Tier 3 enabled
        c.commit()
        n = SkillNormalizer(c, index=SkillIndex.load(c), embedder=FakeEmbedder(),
                            enable_embedding=embed, enqueue=False)
        return n, sid

    @pytest.mark.parametrize("query,partner", _DENY_ORDERED)
    def test_fuzzy_denied_partner_is_blocked(self, query, partner):
        """A high-score fuzzy candidate that is a denied partner must NOT be returned."""
        n, pid = self._one_skill(partner)
        n.index.exact_lookup = lambda *_: None                 # force exact miss
        n.index.fuzzy_best = lambda _ck: (pid, 99.0, partner)  # force denied top candidate
        r = n.normalize(query)
        assert r is None or clean(r.canonical_name) != clean(partner)

    @pytest.mark.parametrize("query,partner", _DENY_ORDERED)
    def test_embedding_denied_partner_is_blocked(self, query, partner):
        """Same guard on Tier 3 (DECISIONS D14): a denied partner as nearest vector is rejected."""
        n, pid = self._one_skill(partner, embed=True)
        n.index.exact_lookup = lambda *_: None
        n.index.fuzzy_best = lambda _ck: None
        n.index.embedding_best = lambda _v: (pid, 0.99)        # force denied nearest neighbour
        r = n.normalize(query)
        assert r is None or clean(r.canonical_name) != clean(partner)

    def test_control_without_denylist_returns_partner(self, monkeypatch):
        """Proves the guards above are load-bearing: neutralise is_denied and the forced
        candidate IS returned — so the assertions above only pass because the denylist works."""
        import skilldelta_norm.cascade as cascade
        monkeypatch.setattr(cascade, "is_denied", lambda a, b: False)
        n, pid = self._one_skill("javascript")
        n.index.exact_lookup = lambda *_: None
        n.index.fuzzy_best = lambda _ck: (pid, 99.0, "javascript")
        r = n.normalize("java")
        assert r is not None and clean(r.canonical_name) == "javascript"
