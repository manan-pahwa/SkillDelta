# Session log — Normalization cascade: post-review follow-ups

**Date:** 2026-07-24
**Task:** Complete the six follow-up tasks in `.docs/normalization-cascade-followups.md`
(index-filter the soft-skill false-accepts, add adversarial + taxonomy-gap golden rows, verify
the denylist is load-bearing, consolidate the eval scripts, wire git + CI), then log everything.

---

## Summary

Shipped all six follow-ups. Two of them **did not behave as the follow-up doc predicted**, and
that gap is the interesting part — documented honestly rather than papered over:

1. **Index filter (T1) fixes 1 of 4 false-accepts, not 4.** The doc assumed all four D19
   soft-skill false-accepts land on ESCO's transversal branch. Only one does. The filter is still
   correct and free (removes the transversal class, loses **zero** true positives), but the other
   three are ordinary sector/occupation-specific competences that no ESCO attribute separates from
   wanted competence targets — the D19 distribution-overlap problem, reaffirmed with metadata.
2. **The adversarial rows (T2) mostly *pass*** because a Tier-1b `base_form` fallback already
   strips parentheticals/versions/headers — but they exposed a real defect in **slashed compounds**
   (`HTML/CSS`→HTML via embedding), fixed with a compound guard (D23).

Final state: **125 fast unit tests pass** (+1 real-model), golden set grown **175→205 rows**,
**accuracy 0.969 / precision 0.982 / recall 0.982**, all CI gates green, git initialised with two
workflows.

---

## What was done, per task

### T1 — filter the transversal branch out of the embedding index (D21)
- `store.py:_load_embeddings` excludes `reuse_level = 'transversal'` (440 rows) from the Tier-3
  matrix; exact/alias lookups stay unfiltered. `reuse_level` populated by `import_esco.py` and
  backfilled into the existing DB by `scripts/backfill_reuse_level.py`.
- **Verified free:** index 13,936→13,496 vectors; zero wanted semantic targets are transversal
  (`Excel`→"use spreadsheets software", `neural networks`, `distributed systems` all retained).
- **Honest result:** 4→**3** false accepts, embedding precision 0.800→**0.842**, 0 TP lost. Only
  `strong work ethic`→"show determination" was transversal; the other three
  (`detail oriented`, `cross functional teams`, `day to day tasks`) target sector/occupation/
  cross-sector competences and remain — because two *wanted* targets are also `skill/competence`,
  no clean structural filter separates them. Recorded as a next step (≥250 rows, then re-tune).
- Made load-bearing by a unit test asserting the index excludes transversal skills.

### T2 — adversarial exact/fuzzy-edge rows + `base_form` fallback (D22) & compound policy (D23)
- Added ~18 rows: parentheticals, versions, header contamination, casing, and `/`-compounds.
- Parenthetical/version/header/casing all resolve via the Tier-1b `base_form` fallback → **1.000**.
- **Slashed compounds exposed a real bug:** the embedding tier was silently collapsing `HTML/CSS`→
  HTML, `JavaScript/TypeScript`→TypeScript, `AWS/GCP/Azure`→GCP. **Policy (D23):** a multi-skill
  compound resolves only if it is itself an exact alias (`CI/CD`), else it's unresolved (splitting
  is the extraction layer's job). Added `is_compound` + a cascade guard; all 6 compound rows now
  **1.000**. Guard is load-bearing (cascade test proves the fake embedder would otherwise collapse
  `JavaScript/TypeScript`→JavaScript).
- Added `base_form`/`is_compound` unit tests to `test_text.py`; base_form + compound tests to
  `test_cascade.py`.

### T3 — `taxonomy_gap` outcome, reported separately (D24)
- `build_golden.py` + runner support `expected_outcome = taxonomy_gap`; correct iff `normalize()`
  returns `None`. 10 rows (`Bun`, `htmx`, `Astro`, `Deno`, `SvelteKit`, `tRPC`, `Polars`, `DuckDB`,
  `LangChain`, `Zustand`), each validated as genuinely absent. Scored/printed in their own section;
  **10/10 correctly unresolved**. The count is the signal for growing the tech supplement.

### T4 — verify the denylist is load-bearing (already built; verified)
- `TestDenylistLoadBearing` parametrizes over **every** denied pair (both orderings) on both the
  fuzzy and embedding tiers, plus a control that neutralises `is_denied`. **Proved it red:**
  temporarily returning `False` from `is_denied()` fails 20 tests (java↔javascript, c↔c++/c#,
  r↔ruby/rust, angular↔angularjs, react↔react native) + the cascade denylist test; restored → green.

### T5 — consolidate to one eval runner (D25)
- `--embed`/`--no-embeddings` ablations already in `run_normalization_eval.py`. Merged the 2 unique
  `labeled_sample.csv` rows into `build_golden.py`; deleted `eval/evaluate.py` + `labeled_sample.csv`;
  updated README to a single runner.

### T6 — git + CI (D26)
- `git init` at `Skill_Delta` root; root `.gitignore` (venv, DB, ESCO CSV, caches, `.env`,
  `settings.local.json`; **keeps** `eval/results/` as the tracked baseline).
- `.github/workflows/ci.yml` (push + PR): fast unit suite, no torch/DB — the required gate.
- `.github/workflows/nightly.yml` (schedule + dispatch): builds the ESCO vocabulary, caches the
  420 MB model, runs `-m embedding`, `--ci-gate`, `--sweep`.
- **Decision:** accuracy `--ci-gate` runs nightly, not per-PR — it needs the full embedded DB +
  model (multi-minute build). No secret needed (local embedder). See D26.

### T7 — logging (this file)
- DECISIONS.md D21–D26; this session log; final eval JSON `eval/results/2026-07-24.json` as the new
  baseline; README numbers updated (175→205 rows, new metrics, adversarial + taxonomy_gap notes).

---

## Results (full set, 205 rows, fuzzy≥92 embed≥0.55)

```
accuracy 0.969 (189/195)   precision 0.982   recall 0.982
per-tier:  exact 1.000 (n=134) · fuzzy 1.000 (n=14) · embedding 0.842 (n=19)
negatives correctly rejected 25/28 (3 false accepts)
taxonomy gaps correctly unresolved 10/10 (reported separately)
new adversarial categories: parenthetical/versioned/header/casing/compound all 1.000
```
**Held-out test split (39 rows):** accuracy 0.974, precision 1.000, recall 0.969.
**Sweep best joint:** fuzzy≥90 embed≥0.55 → accuracy 0.974, precision 0.982, recall 0.988,
false_accepts 3. **CI gates:** accuracy≥0.90 ✅ · dangerous_short=1.00 ✅ · false_accepts=3≤5 ✅.

**The 6 failures (all genuine, unchanged in character from D19):**
| raw | got | expected | why |
|---|---|---|---|
| `djnago` | None | Django | typo 83.3 < fuzzy gate (recall gap) |
| `javascritp` | None | JavaScript | typo 90.0 < fuzzy gate (recall gap) |
| `convolutional neural networks` | None | deep learning | labelled semantic gap (embedding misses) |
| `detail oriented` | "attend to detail regarding jewellery creation" | (no_match) | sector-specific competence overlap |
| `cross functional teams` | "shape organisational teams…" | (no_match) | cross-sector competence overlap |
| `day to day tasks` | "prepare work instructions" | (no_match) | occupation-specific competence overlap |

---

## Files
**Added:** `.github/workflows/ci.yml`, `.github/workflows/nightly.yml`, root `.gitignore`,
`scripts/backfill_reuse_level.py` (from prior session; verified), this log.
**Modified:** `src/skilldelta_norm/text.py` (`base_form` compound-aware, `is_compound`),
`src/skilldelta_norm/cascade.py` (compound guard), `src/skilldelta_norm/store.py` (transversal
filter), `src/skilldelta_norm/db.py` (`reuse_level` migration), `eval/build_golden.py` (adversarial
+ taxonomy_gap + merged rows), `eval/run_normalization_eval.py` (base_form/compound in signals,
taxonomy_gap scoring, ablation flags), `eval/normalization_golden.csv` (175→205),
`tests/test_text.py`, `tests/test_cascade.py`, `tests/test_normalization.py` (denylist load-bearing),
`README.md`, `.docs/DECISIONS.md` (D21–D26).
**Deleted:** `eval/evaluate.py`, `eval/labeled_sample.csv`.
**Eval artifact:** `eval/results/2026-07-24.json` (new baseline), `threshold_sweep_2026-07-24.md`.

## Next steps
1. Grow the golden set to ≥250 rows from **real résumé parses** — unblocked by the résumé-parsing
   layer, which is next (`.docs/resume-parsing-pipeline-spec.md`). Then re-tune on `dev` / report on
   `test`; the 3 residual competence false-accepts are the tail to measure against.
2. Push to GitHub and confirm the first `ci.yml` run is green (requires the user — see handoff note).
3. Once résumé parsing lands, the compound guard (D23) hands `HTML/CSS` etc. to the splitter.
