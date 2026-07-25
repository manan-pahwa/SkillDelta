# Normalization Cascade — Post-Review Follow-Up Tasks

Context: the normalization cascade passes its test/eval spec (65 unit tests, 175-row golden set at 0.960 accuracy, all CI gates green). This document contains concrete fixes and improvements to ship before moving to the resume-parsing layer. Complete them in the order listed — each one builds on the last.

---

## Task 1: Fix the embedding false-accepts at the index level (not a stoplist)

**Problem:** 4 false accepts where resume fluff (`strong work ethic`, `detail oriented`, etc.) embeds ≥0.55 to ESCO transversal/soft competences (`show determination`, etc.). D19 proposed a Tier-3 input stoplist. That only catches fluff you enumerate — resume fluff is unbounded.

**Better fix — filter the target side:** ESCO tags its transversal skills and soft competences distinctly in the taxonomy hierarchy. Exclude them from the **embedding search index** at index-build time, so the semantic tier can never land on them regardless of what input string triggers the search. Keep exact and alias matching against soft skills intact — if someone writes "show determination" verbatim and it's an alias, let it resolve; just don't let the embedding tier reach those entries.

**Implementation steps:**

1. In the ESCO import or the skills table, identify which skills belong to the transversal/soft-competence branch. ESCO's hierarchy or `skillType` field distinguishes these — check the imported data for how this was stored. If no type column exists, add one (`skill_type TEXT` — values like `'skill/competence'`, `'transversal'`, or whatever ESCO uses) and backfill from the ESCO source data.
2. In the embedding index builder (`scripts/build_embeddings.py` or equivalent), filter out rows where `skill_type` indicates transversal/soft when building the vector index. The exact/alias lookup tables remain unfiltered.
3. Re-run the golden eval (`eval/run_normalization_eval.py`). Expected outcome: the 4 false accepts disappear, embedding tier precision rises to 1.000, overall accuracy rises to ~0.983, and no true-positive tech matches are lost (verify explicitly — `Excel`→spreadsheets, `neural networks`, `distributed systems` must still resolve).
4. Log as D21 in `.docs/DECISIONS.md`: what was done, why index filtering beats an input stoplist (generalizes to unseen fluff; no maintenance burden; one-line filter vs growing denylist), and the before/after eval numbers.

**Do NOT change the fuzzy or embedding thresholds.** The fix is structural, not parametric.

---

## Task 2: Add adversarial golden-set rows for exact and fuzzy tiers

**Problem:** Exact and fuzzy both score 1.000 on the current golden set. That's a coverage gap — the set was authored from the same mental model as the alias table, so it doesn't stress the edges where real resume text breaks parsing. Perfect scores on a hand-authored set mean the set isn't hard enough.

**Add rows for these patterns** (aim for 12–20 new rows total across all patterns):

- **Parenthetical qualifiers:** `Python (advanced)`, `SQL (intermediate)`, `React (hooks)`. Expected: should resolve to the base skill. If the cleaning step doesn't strip parentheticals, these will fail exact and may fail fuzzy — that's the point; fix the cleaner or document the gap.
- **Slashed compound skills:** `HTML/CSS`, `JavaScript/TypeScript`, `CI/CD`. These are ambiguous — `HTML/CSS` is arguably two skills. Decide a policy (split on `/` and normalize each half? treat as a single lookup that should fail and go to unresolved?), document it as a decision, and encode that policy as golden-set labels.
- **Version-numbered skills:** `Python 3.11`, `React 18`, `Node.js 20`, `Java 17`. Expected: resolve to the base skill (version is metadata, not a different skill).
- **Concatenated / multi-skill strings:** `JavaScript/TypeScript/Node`, `AWS/GCP/Azure`. Same split-policy question as slashed pairs but with 3+ items.
- **Header contamination:** `Technical Skills: Python`, `Languages: Java`. Simulates a common extraction artifact where a section label gets glued to the first skill. Expected: these should ideally resolve (stripping common prefixes), or at minimum go to unresolved rather than false-matching.
- **Casing edge cases beyond simple folding:** `.NET`, `iOS`, `macOS`, `GraphQL`, `PostgreSQL`. Verify the cleaner preserves semantically meaningful casing patterns.

After adding rows, re-run the eval. Exact and fuzzy will likely drop below 1.000 — that's the correct outcome. For each new failure, either fix the code (if the fix is clean — e.g., strip trailing parentheticals in the cleaner) or accept the limitation and document it. Update the eval results JSON artifact.

**Important:** if a pattern like slashed compounds requires a design decision (split vs. single lookup), log it as a DECISIONS.md entry. Don't silently pick one.

---

## Task 3: Add a `taxonomy_gap` outcome to the golden set

**Problem:** D18 validates that every `expected_canonical` in the golden CSV exists in the taxonomy — good, prevents phantom failures. But this makes one real failure class invisible: skills that *should* exist in the taxonomy and don't. ESCO lags on new frameworks (e.g., a row for `"Bun"` or `"htmx"` or `"Astro"` might have no canonical home). Currently there's no way to encode "this should resolve but our taxonomy has no entry" as an eval outcome, so taxonomy coverage gaps never surface in the metrics.

**Implementation:**

1. In `eval/build_golden.py` and the eval runner, support a third `expected_outcome` value: `taxonomy_gap` (alongside `match` and `no_match`).
2. A `taxonomy_gap` row is "correct" if `normalize()` returns `None` (the skill isn't in the taxonomy, so it correctly goes to unresolved). It's "incorrect" if it false-matches to something else via embedding similarity.
3. Report `taxonomy_gap` rows as a separate section in the eval output — not folded into match/no_match metrics. The count of `taxonomy_gap` rows is your signal for when the tech supplement JSON needs updating.
4. Add 5–10 `taxonomy_gap` rows for genuinely new or niche tools that ESCO is unlikely to cover. Check the taxonomy first to confirm they're actually absent.

---

## Task 4: Verify the denylist is load-bearing in unit tests

**Problem:** The agent recalibrated fixture typos because the spec's examples didn't behave as written — correct and disclosed, but this is exactly the pattern where test coverage can get softened. Verify that the Java/JavaScript denylist (and any other dangerous pairs) is genuinely tested at the unit level, meaning: **deleting the denylist from the code should cause a test to fail.**

**Steps:**

1. Open `tests/test_normalization.py`, find `TestFuzzyTier` (or equivalent).
2. Confirm there are assertions that `normalize("Java").canonical_name == "Java"` (not `"JavaScript"`) and vice versa, and that these assertions would fail if the denylist were removed. The simplest way to verify: temporarily comment out the denylist, run the tests, confirm red, restore.
3. If no test breaks when the denylist is removed, add one that does. The test name should make the intent obvious — e.g., `test_denylist_java_javascript_is_enforced`.
4. Extend to every pair in the denylist table — parametrize if there are more than 3 pairs.

This is a quick check, not a refactor. If the tests already break, just confirm and move on.

---

## Task 5: Consolidate the two eval scripts

**Problem:** Two eval scripts exist (`eval/evaluate.py` + `eval/labeled_sample.csv` and `eval/run_normalization_eval.py` + `eval/normalization_golden.csv`) with overlapping purpose. The golden runner supersedes the original; keeping both creates ambiguity about which is canonical.

**Steps:**

1. Add the ablation flags from `evaluate.py` (the `--embed` threshold override and `--no-embeddings` mode) to `run_normalization_eval.py` if they aren't already there.
2. Merge any labeled rows from `labeled_sample.csv` that aren't already in `normalization_golden.csv` (add them with proper `expected_outcome`, `category`, and `split` columns; validate with `build_golden.py`).
3. Delete `eval/evaluate.py` and `eval/labeled_sample.csv`.
4. Update the README to remove references to the old script. The eval section should point to one runner only.

---

## Task 6: Initialize git and wire CI

**Problem:** "CI isn't wired because the workspace isn't a git repo" is a two-minute fix hiding a real issue. For a portfolio project, the commit history is part of the artifact — recruiters read it. DECISIONS.md D1–D20 and session logs are a great narrative that currently has no timeline. And `--ci-gate` is built but not exercised.

**Steps:**

1. `git init`, create a `.gitignore` (Python defaults + `.venv/`, `__pycache__/`, `eval/results/*.json` if those are ephemeral, `.env`), initial commit with everything as-is.
2. Create `.github/workflows/ci.yml`:
   - Trigger: push to main, all PRs.
   - Steps: checkout, set up Python, install deps from `pyproject.toml`, run `pytest -q -m 'not embedding'` (fast suite), run `python eval/run_normalization_eval.py --ci-gate` (accuracy gates).
   - The embedding-marked tests and `--sweep` run on a `nightly` or manual-dispatch schedule, not per-PR.
3. Push to GitHub. Make sure the first CI run is green.

**Note on secrets:** if the eval runner needs an API key for the embedding model (for the full taxonomy eval), the CI job either needs that secret configured in GitHub, or the `--ci-gate` mode should work with cached/precomputed embeddings that don't require a live API call. Decide which and document it.

---

## Task 7: Log everything and move on

After completing tasks 1–6:

1. Update `.docs/DECISIONS.md` with entries for each decision made (index filtering rationale, slashed-compound policy, taxonomy_gap addition, etc.).
2. Write a session log in `.docs/sessions/`.
3. Re-run the full eval one final time and commit the results JSON as the new baseline.
4. Update the README's eval numbers to reflect the final state.

Then proceed to the resume-parsing layer per `.docs/resume-parsing-pipeline-spec.md`. The path from 175 to 250+ golden rows runs through real resume parses — the parsing layer unblocks the eval growth, not the reverse.
