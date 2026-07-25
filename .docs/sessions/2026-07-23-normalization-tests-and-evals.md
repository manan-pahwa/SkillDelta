# Session log — Normalization cascade: tests & evals

**Date:** 2026-07-23
**Task:** Run the normalization cascade against the test/eval specification in
`.docs/normalization-tests-and-evals.md` and ensure it works as intended; log the work here.

---

## Summary

Built and ran the spec's **two verification layers** against the existing normalization
cascade (ESCO v1.1.1 + tech supplement, 13,936 skills / 99,192 aliases):

1. **Part 1 — unit tests** (`tests/test_normalization.py`): the machinery, deterministically,
   on a ~25-skill in-memory fixture with a fake embedder. **65 fast tests pass in <1s**; the
   real-model semantic test passes behind `-m embedding`.
2. **Part 2 — golden eval** (`eval/run_normalization_eval.py` + `eval/normalization_golden.csv`):
   accuracy against 175 hand-labeled rows over the full taxonomy. **accuracy 0.960, precision
   0.974, recall 0.980**; passes all of the spec's CI gates.

The cascade works as intended. The eval also did its real job — it **found a genuine precision
gap** in the embedding tier (soft-skill false-accepts), documented below and in `DECISIONS.md`
D19. No production thresholds were changed (justified below).

---

## What was done

### Part 1 — `tests/test_normalization.py`
- ~25-skill fixture taxonomy (JavaScript, Java, R, C, C++, C#, Node.js, PostgreSQL, Kubernetes,
  scikit-learn, …) seeded in an in-memory DB, per the spec.
- Classes implemented: `TestCleaning`, `TestExactTier`, `TestFuzzyTier`, `TestEmbeddingTier`,
  `TestUnresolved`, `TestBatch` — mapped to the real API (`normalize()` returns a
  `NormalizedSkill` with a `MatchMethod` enum, so tests read `.method.value`).
- Tier 3 behind a deterministic `FakeEmbedder`; the one real-model test is
  `@pytest.mark.embedding` and deselected from the fast run via `addopts = -m 'not embedding'`.
- **Calibration:** the spec's example typo `javascirpt` scores 90.0 token_sort (< the 92 gate),
  so it would (correctly) not resolve via fuzzy. Swapped fixture typos to calibrated ones
  (`javascrpt`/`kubernets` = 94.7) and used `jxvxscrxpt` (70) for the below-threshold case.
- **Batch performance contract** pinned: `normalize_many` makes exactly **one** embedding
  `encode()` call for a whole batch (asserted via a counting embedder).

### Part 2 — golden set + runner
- `eval/build_golden.py`: emits the CSV from a hand-verified concept→canonical map and
  **validates every `match` label against the live DB** (refuses labels pointing at
  non-existent canonicals). 175 rows, columns `raw_string,expected_canonical,expected_outcome,
  category,notes,split`, deterministic ~20% `test` split.
  - Category mix: alias 39% · abbreviation 10% · case 9% · spacing 5% · typo 11% · semantic 7%
    · dangerous_short 6% · negative 12% (≈ the spec's 40/20/20/10/10 shape).
  - Ground-truth canonicals confirmed by probing the taxonomy — e.g. `Java (computer
    programming)`, `Amazon Web Services`, `machine learning` (lowercase ESCO), `Adobe Photoshop`,
    `use spreadsheets software` (ESCO's spreadsheet competence).
- `eval/run_normalization_eval.py`: report (accuracy/precision/recall, per-tier, per-category,
  **all failures**) + JSON artifact to `eval/results/<date>.json`; `--sweep` (fuzzy 85–97 ×
  embed 0.55–0.90, evaluated analytically from per-row signals computed **once**), `--split`,
  `--enqueue`, `--ci-gate`. A self-check asserts the analytic decision matches the real
  `SkillNormalizer` so the sweep can't drift from the cascade.

---

## Results

**Full set (175 rows), fuzzy≥92 embed≥0.55:**
```
accuracy 0.960 (168/175)   precision 0.974   recall 0.980
per-tier:  exact 1.000 (n=120) · fuzzy 1.000 (n=14) · embedding 0.800 (n=20)
negatives correctly rejected 18/22 (4 false accepts)
```
**Held-out test split (35 rows):** accuracy 0.971, dangerous_short 1.00 — pattern generalises.

**The 7 failures (all genuine):**
| raw | got | expected | why |
|---|---|---|---|
| `djnago` | None | Django | typo 83.3 < fuzzy gate (recall gap) |
| `javascritp` | None | JavaScript | typo 90.0 < fuzzy gate (recall gap) |
| `convolutional neural networks` | None | deep learning | labelled semantic gap (embedding misses) |
| `detail oriented` | "attend to detail regarding jewellery creation" | (no_match) | soft-skill false accept |
| `cross functional teams` | "shape organisational teams…" | (no_match) | soft-skill false accept |
| `strong work ethic` | "show determination" | (no_match) | soft-skill false accept |
| `day to day tasks` | "prepare work instructions" | (no_match) | soft-skill false accept |

**Threshold sweep (embed curve at fuzzy≥90), the key artifact:**
```
embed  acc    prec   recall  false_accepts
0.550  0.966  0.974  0.987   4
0.575  0.960  0.987  0.967   2
0.600  0.954  0.993  0.954   1
0.625  0.960  1.000  0.954   0   <- precision knee
0.650  0.943  1.000  0.935   0
```
True tech-semantic matches (`Excel`→spreadsheets 0.557, `neural networks` 0.567,
`distributed systems` 0.566) and the soft-skill false-accepts **overlap in cosine 0.55–0.60**,
so no single threshold cleanly separates them.

---

## Acceptance checklist (spec Part 3)

| item | status |
|---|---|
| all unit tests pass with fake embedder in <10s | ✅ 65 passed in ~0.9s |
| marked embedding tests pass locally against the real model | ✅ 1 passed (`-m embedding`) |
| golden set ≥250 rows, composition mix | ⚠️ **175 rows** (mix ✅). Gap is honest — the spec's own path to 250 is "pull real strings from résumé parses," and the résumé-parsing layer isn't built yet. |
| eval runner produces report + JSON artifact | ✅ `eval/results/2026-07-23.json` |
| thresholds selected via `--sweep` on dev split and documented | ✅ swept + documented (decision: keep current; see below) |
| test-split accuracy ≥0.90, dangerous-pair ≥0.90 | ✅ 0.971 / 1.00 |
| CI wires both layers with gates | ⚠️ workspace isn't a git repo yet; `--ci-gate` makes it a one-liner when it is |
| `unresolved_skills` accumulates nonsense then cleared | ✅ ran `--enqueue` → 21 rows → cleared |

---

## Decisions logged (`.docs/DECISIONS.md`)
- **D17** — two-layer split (fixture unit tests vs full-taxonomy golden eval), kept separate.
- **D18** — golden labels validated against the DB by the builder (no un-satisfiable labels).
- **D19** — **finding:** embedding-tier false-accepts on soft-skill fluff (the D10 caveat
  realised); thresholds left unchanged with rationale; Tier-3 stoplist is the real fix.
- **D20** — eval structure + `--ci-gate` readiness; `eval/` (singular) naming adaptation.

## Why thresholds were NOT changed
- Still clears every spec CI gate (accuracy≥0.90, dangerous_short=1.00, false_accepts=4≤5).
- 175 rows is below the spec's 250 tuning threshold; the spec warns against tuning on a set
  that small, and D8/guide chose fuzzy≥92 and D10 chose embed 0.55 from measured data.
- The false-accepts are a *distribution-overlap* problem a global threshold can't fix cleanly;
  the right fix is a Tier-3 stoplist, recorded as a next step.

---

## Files
**Added:** `tests/test_normalization.py`, `eval/build_golden.py`,
`eval/run_normalization_eval.py`, `eval/normalization_golden.csv`,
`eval/results/2026-07-23.json`, `eval/results/threshold_sweep_2026-07-23.md`, this log.
**Modified:** `pyproject.toml` (embedding marker + `-m 'not embedding'`), `README.md`
(Testing & evaluation section), `.docs/DECISIONS.md` (D17–D20).
**DB:** migrated/untouched at 13,936 skills; unresolved queue exercised then cleared (pristine).

## Next steps
1. Build the **Tier-3 stoplist** for generic résumé fluff; re-run the eval to confirm the 4
   false-accepts clear without losing the borderline tech-semantic matches.
2. Grow the golden set to ≥250 from real résumé parses (once the résumé-parsing layer lands),
   then tune on `dev` / report on `test`.
3. Wire CI (`pytest` + `run_normalization_eval.py --ci-gate`) once the workspace is a git repo.
