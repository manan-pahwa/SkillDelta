# Normalization Layer — Test & Eval Specification

Purpose: give the coding agent a complete, runnable definition of "the normalization cascade works." Two distinct layers of verification, and the distinction matters: **unit tests** verify the machinery behaves correctly (deterministic pass/fail, run in CI on every commit), while **evals** measure how *accurate* the cascade is against labeled ground truth (produce metrics, tracked over time, gated by thresholds). Do not mix them — a threshold tweak should never break a unit test, and a code refactor should never silently move an eval number.

Assumed interface (adapt names to the actual implementation, but keep the shape):

```python
@dataclass
class NormalizedSkill:
    skill_id: int
    canonical_name: str
    method: str          # 'exact' | 'fuzzy' | 'embedding'
    confidence: float    # 1.0 for exact; scaled for other tiers

def normalize(raw: str) -> NormalizedSkill | None
    # None => enqueued to unresolved_skills
```

---

## Part 1 — Unit Tests (`tests/test_normalization.py`)

Run with pytest. Use a small fixture taxonomy seeded in a test database (or an in-memory repository fake) — do NOT run unit tests against the full ESCO import; a ~25-skill fixture with known aliases makes failures readable. Suggested fixture skills: JavaScript, Java, TypeScript, Python, R, Go, C, C++, C#, .NET, React, Node.js, SQL, PostgreSQL, MySQL, Machine Learning, Deep Learning, Statistics, AWS, Docker, Kubernetes, Git, HTML, CSS, Excel.

### 1.1 Cleaning / preprocessing

```python
class TestCleaning:
    def test_case_folding(self):            assert clean("PYTHON") == clean("python")
    def test_whitespace_collapse(self):     assert clean("  node   js ") == clean("node js")
    def test_punctuation_strip(self):       assert clean("react.js,") == clean("react.js")  # trailing punct only
    def test_preserves_meaningful_symbols(self):
        # '+' and '#' are semantic — C++ and C# must NOT collapse to 'c'
        assert clean("C++") != clean("C")
        assert clean("C#") != clean("C++")
    def test_dot_suffix_handling(self):
        # whatever rule was implemented for '.js' variants, pin it down:
        assert normalize("react.js").skill_id == normalize("reactjs").skill_id
    def test_empty_and_whitespace_input(self):
        assert normalize("") is None
        assert normalize("   ") is None
    def test_unicode_input(self):
        assert normalize("Pythön") is not None  # should still resolve via fuzzy/embedding, not crash
```

### 1.2 Exact tier

```python
class TestExactTier:
    def test_canonical_name_hits(self):
        r = normalize("JavaScript")
        assert (r.method, r.confidence) == ("exact", 1.0)
    def test_alias_hits(self):
        assert normalize("JS").canonical_name == "JavaScript"
        assert normalize("ECMAScript").canonical_name == "JavaScript"
    def test_exact_beats_fuzzy(self):
        # a string that IS an alias must never fall through to fuzzy
        assert normalize("sklearn").method == "exact"   # given 'sklearn' seeded as alias
    def test_single_letter_skills(self):
        # 'R' and 'C' and 'Go' are real skills AND dangerous fuzzy bait
        assert normalize("R").canonical_name == "R"
        assert normalize("Go").canonical_name == "Go"
```

### 1.3 Fuzzy tier

```python
class TestFuzzyTier:
    def test_typo_resolves(self):
        r = normalize("Javascirpt")
        assert r.canonical_name == "JavaScript" and r.method == "fuzzy"
    def test_word_order(self):
        assert normalize("js node").canonical_name == "Node.js"
    def test_threshold_respected(self):
        # a string just below threshold must NOT match; pick one measured against your scorer
        assert normalize("Jxvxscrxpt") is None or normalize("Jxvxscrxpt").method == "embedding"
    def test_denylist_java_javascript(self):
        # THE classic failure. 'Java' must never fuzzy-match to 'JavaScript' or vice versa.
        assert normalize("Java").canonical_name == "Java"
        assert normalize("Javas").canonical_name != "JavaScript"
    def test_denylist_pairs(self):
        # extend with every pair in the denylist table; parametrize
        for raw, must_not_be in [("C++", "C#"), ("MySQL", "SQL"), ("TypeScript", "JavaScript")]:
            r = normalize(raw)
            assert r is None or r.canonical_name != must_not_be or r.canonical_name == raw
```

### 1.4 Embedding tier

Embedding calls should be behind an interface so unit tests can run without the model. Two modes: (a) fake embedder returning fixed vectors for determinism, (b) an opt-in marker (`@pytest.mark.embedding`) that runs against the real model locally / nightly, skipped in fast CI.

```python
class TestEmbeddingTier:
    def test_semantic_variant(self, real_embedder):        # marked slow
        r = normalize("statistical modelling")
        assert r.canonical_name == "Statistics" and r.method == "embedding"
    def test_threshold_rejection(self, fake_embedder_low_sim):
        assert normalize("underwater basket weaving") is None
    def test_confidence_is_cosine(self, fake_embedder):
        r = normalize("some-variant")
        assert 0.0 <= r.confidence <= 1.0 and r.confidence == pytest.approx(expected_cosine)
```

### 1.5 Unresolved queue & bookkeeping

```python
class TestUnresolved:
    def test_unmatched_string_enqueued(self, db):
        normalize("flurbotron")                    # nonsense
        assert db.unresolved_contains("flurbotron")
    def test_enqueue_deduplicates(self, db):
        normalize("flurbotron"); normalize("flurbotron")
        assert db.unresolved_count("flurbotron") == 1   # or occurrence counter increments
    def test_method_and_confidence_always_recorded(self):
        for raw in ["JavaScript", "Javascirpt", "statistical modelling"]:
            r = normalize(raw)
            assert r.method in {"exact", "fuzzy", "embedding"} and r.confidence > 0
    def test_idempotent(self):
        assert normalize("JS") == normalize("JS")   # same input, same output, no state leakage
```

### 1.6 Batch behavior (if a `normalize_batch` exists)

Order preservation, no cross-contamination, and one embedding call for the whole batch rather than N calls (assert on the fake embedder's call count — this is a performance contract worth pinning).

---

## Part 2 — The Golden Eval Set

### 2.1 Format

One file, versioned in the repo: `evals/normalization_golden.csv`

```csv
raw_string,expected_canonical,expected_outcome,category,notes
JS,JavaScript,match,alias,
Javascript,JavaScript,match,case_variant,
react js,React,match,spacing_variant,
Javascirpt,JavaScript,match,typo,
sklearn,scikit-learn,match,alias,
statistical modeling,Statistics,match,semantic,
Java,Java,match,dangerous_short,must NOT map to JavaScript
R,R,match,dangerous_short,
golang,Go,match,alias,
MS Excel,Excel,match,alias,
communication skills,Communication,match,soft_skill,
flurbotron,,no_match,nonsense,should go to unresolved
Photoshop,Adobe Photoshop,match,brand_variant,
k8s,Kubernetes,match,abbreviation,
postgres,PostgreSQL,match,alias,
ML,Machine Learning,match,abbreviation,ambiguous-ish; decide and pin
```

Target 250–300 rows. Composition guidance so the set exercises every tier: roughly 40% exact/alias cases, 20% typos and spacing/case variants (fuzzy tier), 20% semantic variants and abbreviations (embedding tier), 10% dangerous near-misses (Java/JavaScript, C/C++/C#, SQL/MySQL, R as a lone letter inside other words), 10% true negatives (nonsense, non-skills like "team player" if out of taxonomy, phrases like "5 years of"). Sourcing: pull real raw strings from actual resume parses once the pipeline runs — real data always contains variants nobody invents by hand. Label expected_canonical by hand; that's the point.

Rules for maintaining the file: it is append-mostly; never edit a row to make a failing eval pass without a note in the row's `notes` field and a commit message explaining why the label was wrong. When a real-world normalization bug is found, its raw string gets added as a row (regression eval).

### 2.2 The eval runner (`evals/run_normalization_eval.py`)

A script, not a pytest file. It loads the golden CSV, runs `normalize()` on every row against the **full production taxonomy** (unlike unit tests), and produces a metrics report:

```
== Normalization Eval — 2026-07-23 — taxonomy rev abc123 ==
overall:      accuracy 0.936   (262/280 correct)
match rows:   precision 0.951  recall 0.918
no-match rows: correctly rejected 24/28 (4 false accepts)

per-tier contribution:
  exact:      41.4% of matches   accuracy 1.000
  fuzzy:      31.1% of matches   accuracy 0.943
  embedding:  27.5% of matches   accuracy 0.871

per-category accuracy:
  alias 1.00 | typo 0.96 | semantic 0.85 | dangerous_short 0.93 | negatives 0.86

failures (all listed, always):
  raw='ML'            got=None                 expected='Machine Learning'   tier=none
  raw='Javas'         got='JavaScript'(fuzzy .93) expected='Java'            << denylist gap
  ...
```

Definitions, so the numbers are unambiguous: a **match row** is correct iff the returned canonical equals expected; a **no_match row** is correct iff `normalize()` returns None. **Precision** = of everything the cascade matched, fraction matched to the right canonical (wrong-canonical matches AND false accepts of negatives both count against it). **Recall** = of all rows that should match, fraction that did (to anything correct). Write results as a JSON artifact too (`evals/results/<date>.json`) so trends are diffable across commits.

### 2.3 Threshold tuning mode

The same script with `--sweep`: for the fuzzy threshold sweep 85..97 and for the embedding threshold sweep 0.65..0.90 (grid), report accuracy at each point, print the best joint setting. This is how thresholds get chosen — against the golden set, never by feel. Record the chosen values and the sweep output in the repo (`evals/results/threshold_sweep_<date>.md`). Guard against overfitting the golden set: once it exceeds ~250 rows, hold out a random 20% (`split` column: dev/test), tune on dev, report on test.

### 2.4 CI gates

In GitHub Actions: unit tests must pass on every PR (fast, fake embedder). The eval runs on PRs touching normalization code, the taxonomy, or thresholds, with hard gates — fail the build if overall accuracy < 0.90, dangerous_short category < 0.90, or false-accept count on negatives > 5. Print the failure table in the CI log so regressions are diagnosable from the run page.

---

## Part 3 — Acceptance Checklist

The normalization layer is "done" when: all unit tests pass with the fake embedder in < 10s; the marked embedding tests pass locally against the real model; the golden set has ≥ 250 labeled rows covering the composition mix above; the eval runner produces the report + JSON artifact; thresholds were selected via `--sweep` on the dev split and documented; test-split accuracy ≥ 0.90 with dangerous-pair accuracy ≥ 0.90; CI wires both layers with the gates above; and `unresolved_skills` visibly accumulates the nonsense rows after an eval run (verifying the queue works end-to-end, then clear it).
