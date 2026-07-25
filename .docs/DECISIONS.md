# DECISIONS.md — Skill Delta

Every non-obvious tradeoff made while building Skill Delta, with rationale and the
alternatives rejected. Kept per the build guide's closing note ("Recruiters and
interviewers read that file more carefully than code").

Format: **Decision** → *Why* → *Alternatives considered*. Newest section at the bottom.

---

## Layer 1 — Skill Normalization Cascade (build guide §2)

This is the first component built. The guide flags it as the highest-leverage part of
the system: every downstream feature (matching, gap analysis, roadmaps, market intel)
operates on canonical skill IDs produced here, not raw strings.

### D1. Scope: full four-tier cascade
**Decision:** Implement all four tiers from §2 — exact → fuzzy → embedding → unresolved
queue — not a subset.
**Why:** Downstream matching (§4) depends on high recall from normalization; the
embedding tier is what catches semantic variants ("statistical modeling" → "Statistics")
that no string method finds. Building it now avoids a rework later.
**Alternatives:** Exact-only or exact+fuzzy skeletons (faster to ship, lower recall).
Rejected — chosen explicitly by the project owner.

### D2. Taxonomy source: ESCO v1.1.1 via the tabiya-tech mirror
**Decision:** Seed the vocabulary from ESCO, downloaded as clean CSV from the
`tabiya-tech/tabiya-open-dataset` GitHub mirror (raw file
`tabiya-esco-v1.1.1/csv/skills.csv`), rather than the official ESCO portal.
**Why:** The guide recommends ESCO for its pre-built alias coverage (`altLabels`). The
official portal (esco.ec.europa.eu) serves downloads behind a JavaScript license-accept
form that can't be fetched programmatically with a plain GET. The tabiya mirror exposes
the same ESCO data as direct raw-GitHub CSVs (columns: `ORIGINURI`, `PREFERREDLABEL`,
`ALTLABELS`, `SKILLTYPE`, `REUSELEVEL`, `DESCRIPTION`) — a clean, scriptable source that
preserves the ESCO URI for provenance.
**License:** ESCO is reusable under Commission Decision 2011/833/EU (attribution:
"This service uses the ESCO classification of the European Commission"). See README.
**Alternatives:** (a) Official portal — not automatable. (b) ESCO REST API — 13k+
requests, rate-limited. (c) A hand-authored starter seed — lower coverage; the owner
chose full ESCO.

### D3. Tech supplement layered on top of ESCO
**Decision:** After importing ESCO, augment it with a small curated tech-skill supplement
(`scripts/tech_supplement.json`) covering short/industry aliases ESCO lacks or lags on —
e.g. "js" → JavaScript, "sklearn" → scikit-learn, "react js" → React, "k8s" → Kubernetes.
Supplement entries **attach to an existing ESCO skill** when one matches by canonical
name/alias; otherwise they create a new skill.
**Why:** ESCO is broad but phrases skills as formal competences and misses fast-moving
framework names and colloquial abbreviations — exactly the strings resumes/job posts use.
The guide explicitly recommends "a supplemental table of tech-specific skills ESCO misses."
Attaching aliases to existing skills (instead of always creating new rows) avoids
duplicate canonical entries like two "JavaScript" skills.
**Alternatives:** ESCO only (misses "js"/"sklearn"); supplement as independent skills
(creates duplicates that would split matches).

### D4. Storage: SQLite now, Postgres+pgvector-compatible schema
**Decision:** Store the vocabulary, aliases, embeddings, and unresolved queue in local
SQLite. Embeddings are kept as float32 BLOBs (unit vectors); Tier-3 similarity is an
in-process NumPy cosine over a matrix loaded at startup.
**Why:** Zero external infra — the layer runs on a fresh checkout with no Docker/DB
server. At this scale (~13k skills) an exact in-memory cosine is sub-10ms, so pgvector's
ANN index buys nothing yet (the guide makes this same point). The schema mirrors the
guide's Postgres DDL so a later port is mechanical: swap the BLOB column for `VECTOR(768)`
and the NumPy scan for a pgvector `<=>` query.
**Alternatives:** Postgres+pgvector via Docker (matches final stack, needs Docker running);
hosted Supabase (needs credentials). Deferred — chosen by the owner as "SQLite for now."

### D5. Function contract: the guide's `normalize(raw) -> NormalizedSkill | None`
**Decision:** The public API is `normalize(raw: str) -> NormalizedSkill | None`, matching
§2's pseudocode exactly: returns a typed result carrying `skill_id`, `method`
("exact"/"fuzzy"/"embedding"), and `confidence`; returns `None` (and enqueues to the
unresolved table) when nothing clears threshold.
**Why:** Requested by the owner; keeps this layer a drop-in for the downstream matcher
described in §4, which consumes exactly these fields.

### D6. Embedding model: sentence-transformers `all-mpnet-base-v2` (configurable)
**Decision:** Tier 3 uses `all-mpnet-base-v2` (768-dim) via sentence-transformers, the
guide's stated reliable default. Model name is overridable by env var
(`SKILLDELTA_EMBED_MODEL`) so `all-MiniLM-L6-v2` (faster/smaller) or a BGE/E5 model can be
swapped in without code changes.
**Why:** Matches the guide; Python 3.14 (cp314) was verified to have a working `torch`
2.13.0 wheel, so no substitution was forced. The model loads lazily (only when the
embedding tier is actually reached) and the cascade degrades gracefully to exact+fuzzy if
the model can't be loaded, so exact/fuzzy usage never pays the load cost.
**Alternatives:** `fastembed` (ONNX, no torch — lighter but diverges from the guide);
a hosted embedding API (needs an API key the project doesn't have yet).

### D7. Text cleaning preserves special-character skills
**Decision:** `clean()` casefolds, NFKC-normalizes, trims/collapses whitespace, and strips
*outer* punctuation, but does **not** blindly strip all punctuation. A second "squash" key
removes internal separators (`. _ - /`) so "node.js" / "node js" / "nodejs" collapse
together, while `+` and `#` are preserved so "C++", "C#", "F#" stay distinct from "C".
**Why:** Naive punctuation stripping is a classic normalization bug — it merges "C++"→"c"
and "C#"→"c". The guide calls out normalizing ".js/js suffixes" specifically; the
two-key design does that without destroying operator-bearing skill names.

### D8. Fuzzy safety: high threshold + explicit denylist
**Decision:** Tier 2 uses rapidfuzz `token_sort_ratio ≥ 92` and additionally rejects any
match whose (query, candidate) pair is in a hand-maintained denylist
(`denylist.py`: java↔javascript, c↔c++, r↔ruby, …).
**Why:** The guide warns fuzzy matching's failure mode is "confidently wrong matches like
Java → JavaScript." The high cutoff blocks most; the denylist is belt-and-suspenders for
known dangerous near-pairs.

### D9. Collision priority: tech supplement > canonical label > ESCO alt-label
**Decision:** When one cleaned surface string maps to more than one skill, the exact-match
index resolves the collision by source priority: curated tech supplement first, then any
skill's canonical (preferred) label, then generic ESCO alt-labels.
**Why:** Two real collisions during the build forced this. (1) ESCO lists "TensorFlow" as
an *alt-label* under the broad "computer vision" competence — an early attach-by-alias step
merged the supplement's TensorFlow into "computer vision". Fixed by attaching supplement
entries only on canonical-name match (D3) *and* by ranking alt-labels lowest here.
(2) ESCO has a preferred label "SPARK" (a formal-verification language) whose cleaned key
"spark" collided with Apache Spark's alias — ranking the curated tech supplement first
makes "spark" → Apache Spark, which is what a tech résumé means. The supplement is small
and hand-audited, so letting it win is safe and is precisely its purpose (the guide's
"tech-specific skills ESCO misses or lags on").
**Alternatives:** Rank ESCO canonicals first (principled "preferred label beats alias", but
sends common tech tokens to obscure ESCO entries); no priority / first-writer-wins
(non-deterministic across imports).

### D10. Embedding threshold = 0.55, set from measured data (not the guide's 0.80)
**Decision:** Default Tier-3 cosine threshold is **0.55**, down from the guide's suggested
0.75–0.85 starting range.
**Why:** Measured the actual cosine distribution of `all-mpnet-base-v2` on this vocabulary
before choosing. There is a wide, clean separation:

| case | example | cosine |
|------|---------|--------|
| true semantic match | `container orchestration` → Kubernetes | 0.644 |
| true semantic match | `deep neural networks` → deep learning | 0.588 |
| true semantic match | `natural language understanding` → natural language processing | 0.579 |
| fuzzy-missed typo | `tensorflwo` → TensorFlow | 0.631 |
| gibberish (negative) | `qwlkkj supercalifragil` → (nearest) | 0.283 |
| gibberish (negative) | `the quick brown fox` → (nearest) | 0.337 |

Genuine matches cluster at **0.58–0.65**; negatives top out around **0.35**. The guide's
0.80 sits *above* the true-positive cluster, so it discards real matches (eval recall 0.957
vs 1.000, and the embedding tier contributes 2% of matches instead of 6%). 0.55 sits in the
empty gap between the two clusters. This is the guide's "tune against a labeled set" step,
done with numbers.
**Caveat:** tuned on only ~50 strings; a 200–300 set could move it. `evaluate.py --embed`
exists to re-sweep. Denylist is not (yet) applied to the embedding tier — a note for when
the labeled set is large enough to measure Tier-3 precision properly.

### D11. Python 3.14 + PyTorch verified before committing to sentence-transformers
**Decision:** Kept the guide's sentence-transformers/`all-mpnet-base-v2` embedder rather
than substituting an ONNX/`fastembed` or API embedder.
**Why:** The host runs Python 3.14 (cp314), very new. Before building on it, verified
`torch` 2.13.0 ships a cp314 wheel and installs cleanly, so no substitution was forced. The
embedder still loads lazily and the cascade degrades to exact+fuzzy if the model is absent,
so environments without torch keep working.

---

## Layer 1 (cont.) — Tier 4: the human-in-the-loop resolution loop (build guide §2)

The cascade (tiers 1–3) was complete and evaluating at 1.0, but tier 4 was only *half*
built: the `unresolved_skills` queue was populated and served read-only. The guide frames
the review loop as the payoff — "this human-in-the-loop loop is how your taxonomy improves
with use, and describing it shows systems maturity." These entries build the other half:
the mechanism that promotes a queued string into the vocabulary. (README had listed it as
the top open item under "next steps".)

### D12. Resolutions are an audit trail, not a delete
**Decision:** Resolving a queue entry does **not** remove the row. Four columns were added
to `unresolved_skills` — `status` (`pending`|`resolved`|`rejected`), `resolution`
(`alias`|`new_skill`|`junk`), `resolved_skill_id`, `resolved_at` — and the row is stamped
in place. Three resolvers in `review.py`: `resolve_as_alias` (attach to an existing skill),
`resolve_as_new_skill` (create + attach), `reject` (junk).
**Why:** The queue then records *how every string was ultimately handled*, which is the
systems-maturity signal the guide is pointing at — you can answer "what did we do with
`ffmpeg` last month?" and measure the loop (resolve vs reject rates). It also makes actions
idempotent-guarded: a second attempt to resolve the same entry is refused (`_require_pending`)
rather than silently double-writing an alias.
**Alternatives:** Delete on resolve (loses the history and the audit story); a separate
`resolutions` log table (more normalized, but overkill at this scale — the queue row already
has a UNIQUE `cleaned` key to hang the decision on).

### D13. Resolutions hot-update the in-memory index (no restart)
**Decision:** Each resolver optionally takes the live `SkillIndex` and mutates it in place
(`add_alias_live`, `add_skill_live`) in lockstep with the DB write, so a resolution is
visible to `/normalize` on the very next call. `add_alias_live` **overwrites** any exact key
(a reviewer's mapping is authoritative), unlike `load()`'s import-time `setdefault` priority
(D9) — though in practice the string was unresolved, so no exact key existed. The CLI passes
no index (the next process load rebuilds it from the DB); the long-running API server passes
its held index.
**Why:** The store loads a ~14k-row index (+78MB embedding matrix) at startup; reloading it
per resolution would make the review UI feel broken. Incremental in-memory updates are O(1)
for an alias and an `np.vstack` append for a new skill's vector.
**Alternatives:** Reload the whole index after each write (simple, but slow and drops the
lazily-loaded embedder); require a server restart (unacceptable for an interactive queue).

### D14. Denylist now guards the embedding tier too — closes the D10 caveat
**Decision:** Tier 3 now applies the same `is_denied` check as Tier 2 before accepting a
semantic match: a denied pair (java↔javascript, c↔c++, …) is refused even if cosine clears
threshold, and the string falls through to unresolved.
**Why:** D10 explicitly flagged this as an open hole — the embedding threshold (0.55) is
loose, and the semantic tier can produce the *same* confidently-wrong near-pairs the guide
warns about for fuzzy. A hermetic test proves it both ways: "java" (which the fake embedder
places at cosine 1.0 to JavaScript) is blocked, and with the denylist neutralised the same
call *does* return JavaScript — so the guard, not some other filter, is what stops it. Eval
stays 1.000/1.000 (no labeled positive is a denied pair), so the guard is free.
**Alternatives:** Leave Tier 3 unguarded (keeps a known false-positive channel open);
a separate embedding-specific denylist (no evidence yet it needs to differ from Tier 2's).

### D15. In-place `ALTER TABLE` migration, not a rebuild
**Decision:** The new columns are added by an idempotent `db.migrate()` (checks
`PRAGMA table_info`, `ALTER TABLE ADD COLUMN` for anything missing), called from
`init_schema` and from every entry point that opens the DB (app lifespan, review CLI). The
existing 78 MB DB was upgraded in place — no re-import, no re-embedding.
**Why:** A full `import_esco.py --reset` re-downloads ESCO and re-embeds ~14k skills
(minutes + the model download). `ADD COLUMN` is instant and the column defaults backfill
existing rows. Idempotency means it's safe to call on every startup, so a stale checkout
self-heals.
**Alternatives:** Alembic (the guide's eventual choice for the Postgres port; premature for
one SQLite table today); document a manual rebuild (wasteful, error-prone).

### D16. Manually-added skills default to exact-only (embedding is opt-in)
**Decision:** `resolve_as_new_skill` attaches the new skill and its alias but computes a
Tier-3 embedding **only if an embedder is supplied** (CLI `--embed`, or the API `embed:true`
which loads the shared model). Without it the skill matches exactly via its alias and can be
back-filled later by `scripts/build_embeddings.py`.
**Why:** Loading the 420 MB model just to embed one skill is a poor default for a quick queue
review; exact matching already works immediately from the alias. Making the vector a target
of *future* semantic matches is the only thing deferred, and `build_embeddings.py
--missing-only` back-fills exactly those rows (`WHERE embedding IS NULL`) in one cheap batch.
**Guard:** `resolve_as_new_skill` refuses if a skill with that canonical name already exists
(clean-name match) — that case is an *alias*, and creating a duplicate would split matches
across two canonical rows, the exact failure D3/D9 fought to avoid.

---

## Layer 1 (cont.) — Test & eval build-out (per .docs/normalization-tests-and-evals.md)

Implemented the spec's two verification layers — deterministic **unit tests** (fixture
taxonomy, fake embedder) and an accuracy **eval** (golden set, full taxonomy) — kept strictly
separate as the spec insists. See `.docs/sessions/` for the full session log.

### D17. Two-layer split: fixture unit tests vs full-taxonomy golden eval
**Decision:** `tests/test_normalization.py` runs against a ~25-skill in-memory fixture with a
fake embedder (fast, deterministic, in CI); `eval/run_normalization_eval.py` runs against the
full 13.9k-skill taxonomy + real model over a hand-labeled golden CSV (metrics, opt-in). The
real-model semantic tests are marked `@pytest.mark.embedding` and deselected from the fast run
(`addopts = -m 'not embedding'`).
**Why:** The spec's core principle — "a threshold tweak should never break a unit test, and a
code refactor should never silently move an eval number." Machinery correctness and accuracy
are different questions with different failure modes; mixing them makes both untrustworthy.

### D18. Golden labels are validated against the DB by a builder
**Decision:** The golden CSV is emitted by `eval/build_golden.py` from a hand-verified
concept→canonical map; the builder refuses to write a `match` row whose `expected_canonical`
isn't a real skill canonical (casefolded) in the taxonomy.
**Why:** A label pointing at a non-existent canonical is un-satisfiable — it would show up as a
permanent "failure" that no code change can fix, poisoning the metric. Validating at build time
means every failure the eval reports is a *real* cascade gap, not a typo in the labels. The
canonical strings were confirmed by probing the taxonomy (e.g. `Java (computer programming)`,
`Amazon Web Services`, `machine learning` lowercase, `use spreadsheets software`).

### D19. Eval finding — embedding tier false-accepts on soft-skill fluff (the D10 caveat, realised)
**Decision (finding, not yet a code change):** At the current thresholds (fuzzy≥92, embed≥0.55)
the golden set (175 rows) scores **accuracy 0.960, precision 0.974, recall 0.980**, per-tier
exact/fuzzy 1.000 and **embedding 0.800**. All 7 failures are genuine: 2 sub-threshold typos
(`djnago`, `javascritp`), 1 labelled semantic gap (`convolutional neural networks`→deep
learning), and **4 false accepts** where resume fluff embeds ≥0.55 to ESCO soft-competences
(`strong work ethic`→"show determination", `detail oriented`→a jewellery competence, …).
**Why it matters:** This is exactly the D10 caveat ("denylist not applied to the embedding
tier; Tier-3 precision unmeasured until the labelled set is bigger") coming true. The
`--sweep` curve shows the tension precisely: true tech-semantic matches (`Excel`→spreadsheets
0.557, `neural networks` 0.567, `distributed systems` 0.566) and soft-skill false-accepts
**overlap in cosine ~0.55–0.60**, so no single global threshold separates them — raising to
embed≥0.625 gets precision 1.000 but drops recall 0.987→0.954 (loses those real matches).
**Decision on thresholds:** **left unchanged** (fuzzy≥92, embed≥0.55). Rationale: (a) it still
passes every spec CI gate — accuracy≥0.90, dangerous_short=1.00, false_accepts=4≤5; (b) the set
is 175 rows (<250), and the spec warns against tuning on a set that small; (c) D8/guide chose
fuzzy≥92 and D10 chose 0.55 from measured data — a 4-row soft-skill artifact shouldn't override
that. The real fix is a **Tier-3 stoplist** for generic resume fluff (extends the D14 denylist
idea to negatives), which separates the overlapping distributions where a threshold cannot.
**Recorded next steps:** grow the golden set to ≥250 from real résumé parses (blocked on the
résumé-parsing layer), then tune on the dev split / report on test; build the Tier-3 stoplist.

### D20. Eval structure and CI-gate readiness; naming adaptation
**Decision:** Kept the earlier lightweight `eval/evaluate.py` + `labeled_sample.csv` and added
the spec's Part 2 alongside it in the same `eval/` dir (the spec says `evals/`; adapted to the
existing singular `eval/` to avoid two parallel dirs — the spec explicitly allows adapting
names). `run_normalization_eval.py --ci-gate` exits non-zero on gate failure so a CI job is a
one-liner even though this workspace isn't a git repo yet (no Actions wired).
**Why:** Minimise churn, honour the spec's shape (golden CSV, runner, `results/<date>.json`,
`--sweep`, dev/test split), and make the accuracy layer drop-in for CI later.

---

## Layer 1 (cont.) — Post-review follow-ups (per .docs/normalization-cascade-followups.md)

Six queued fixes shipped before moving to the résumé-parsing layer. See `.docs/sessions/` for
the full session log; numbers below are the honest before/after, including where the follow-up
doc's *predicted* outcome didn't survive contact with the data.

### D21. Filter ESCO's transversal branch out of the embedding index (not an input stoplist)
**Decision:** Exclude skills whose ESCO `reuseLevel = 'transversal'` (440 rows — soft/general
competences like "show determination", "work in a team") from the **Tier-3 vector matrix** at
index-load time (`store.py:_load_embeddings`, `WHERE reuse_level != 'transversal'`). Exact and
alias lookups stay **unfiltered** — a verbatim transversal label still resolves via Tier 1; only
the *semantic* tier can't land on one. Vectors stay in the DB, so the filter is reversible and
needs no re-embed. `reuse_level` is populated by `import_esco.py` (fresh builds) and
`scripts/backfill_reuse_level.py` (in-place upgrade of the existing 78 MB DB).
**Why index-side, not an input stoplist:** D19 proposed a Tier-3 *input* stoplist for resume
fluff; the follow-up correctly argued that only catches fluff you enumerate (unbounded), whereas
filtering the *target* side generalises to any input. Confirmed free: excluding the 440
transversal rows loses **zero** true positives (no wanted semantic target — `Excel`→"use
spreadsheets software", `neural networks`, `distributed systems` — is transversal).
**Honest before/after — the predicted "all 4 false-accepts disappear" did NOT hold.** The
follow-up assumed all four D19 soft-skill false-accepts land on the transversal branch. Only one
does (`strong work ethic`→"show determination", transversal). The other three target *ordinary*
competences — `detail oriented`→"attend to detail regarding jewellery creation" (sector-specific),
`cross functional teams`→"shape organisational teams…" (cross-sector), `day to day tasks`→"prepare
work instructions" (occupation-specific) — none tagged transversal. No single ESCO attribute
separates them from wanted targets, because two wanted targets (`Excel`→"use spreadsheets
software", `unit testing`→"perform software unit testing") are themselves `skill/competence`. So
the filter removes the transversal *class* cleanly (4→3 false accepts, embedding precision
0.800→0.842, 0 TP lost) and the residual three are reaffirmed as the D19 distribution-overlap
problem — recorded as a next step (≥250-row set from real résumés, then re-tune), **not** papered
over. Made load-bearing by a unit test that the index excludes transversal skills.
**Alternatives rejected:** input stoplist (D19 — enumerated, unbounded); filtering all
`skill/competence` (drops the two wanted competence targets above); raising the threshold to 0.625
(precision 1.000 but recall 0.988→0.954, loses real matches — D19's sweep).

### D22. Adversarial résumé-edge rows + a Tier-1b `base_form` fallback
**Decision:** Added ~18 adversarial golden rows (parentheticals `Python (advanced)`, versions
`React 18`, header contamination `Technical Skills: Python`, casing `iOS`) that stress the cleaner
where a hand-authored set doesn't. To make them resolve *correctly* rather than just documenting a
gap, the cascade gained a **Tier-1b fallback**: on an exact miss it retries the exact lookup on a
qualifier-stripped `base_form(raw)` (`text.py`) that strips a trailing parenthetical, a trailing
version number, and a leading `"Section: "` label. It runs only after a direct exact miss, never
overrides a real hit, and never touches stored keys.
**Why:** These are real extraction artifacts, not contrived — a section header glued to the first
skill, a version suffix, an "(advanced)" annotation. Stripping them in a bounded, well-understood
way is a clean fix (all parenthetical/versioned/header/casing rows now score 1.000) and is far
safer than loosening thresholds. Perfect exact/fuzzy scores on the old set meant it wasn't hard
enough (the follow-up's point); these rows make the set earn its number.
**Alternatives:** leave them failing and document (rejected — the fix is clean and bounded);
strip qualifiers from *stored* keys too (rejected — would corrupt legitimate names like
"C (programming language)").

### D23. Slashed compounds resolve only by exact match, else unresolved (a guard, not a split)
**Decision:** A `/`-joined multi-skill string (`HTML/CSS`, `JavaScript/TypeScript`,
`AWS/GCP/Azure`) is treated as **out of scope for normalization**: after the exact/base-form tiers
miss, a compound guard (`is_compound` in `text.py`, wired into `cascade.py`) sends it straight to
the unresolved queue instead of letting fuzzy/embedding collapse it to one arbitrary component. A
compound that is *itself* a single named concept with an exact alias (`CI/CD`) still resolves,
because Tier 1 runs before the guard.
**Why:** Before the guard, `HTML/CSS`→HTML, `JavaScript/TypeScript`→TypeScript, `AWS/GCP/Azure`→GCP
— the embedding tier silently picked one half, a confidently-wrong result. `normalize()`'s contract
is *one* skill or `None`; a string naming several skills belongs to the extraction/tokenization
layer (résumé parsing), which will split it and normalize each half. Refusing is the honest answer
until that layer exists. Encoded as golden labels: `CI/CD`→match, the rest→no_match; all 6 compound
rows now score 1.000. The guard is load-bearing (a cascade test proves the fake embedder would
otherwise collapse `JavaScript/TypeScript`→JavaScript).
**Alternatives:** split on `/` and normalize each half here (rejected — a normalizer returning a
*set* breaks the `→ single skill` contract every downstream caller depends on; splitting is the
parser's concern); let the embedding tier pick one (rejected — non-deterministic, silently wrong).

### D24. A third eval outcome — `taxonomy_gap` — reported separately from precision/recall
**Decision:** `build_golden.py` and the runner support `expected_outcome = taxonomy_gap` beside
`match`/`no_match`. A `taxonomy_gap` row (10 added: `Bun`, `htmx`, `Astro`, `Deno`, `SvelteKit`,
`tRPC`, `Polars`, `DuckDB`, `LangChain`, `Zustand`) is **correct iff `normalize()` returns `None`**
— the tool genuinely isn't in ESCO, so unresolved is right; a false-match to something else is the
failure. These rows are scored and printed in their **own** section, never folded into the
match/no_match metrics. The builder validates each is genuinely absent (no exact/alias hit), the
mirror of D18's "canonical must exist" check.
**Why:** D18 guaranteed every `match` label is satisfiable, which silently hid the *opposite*
failure class — skills that *should* have a taxonomy home and don't (ESCO lags on new frameworks).
Folding them into recall would punish the cascade for an ESCO coverage gap it can't fix; keeping
them separate turns the gap into a **signal**: when the `taxonomy_gap` count climbs, that's the cue
to grow `tech_supplement.json`, not to touch thresholds. Currently 10/10 correctly unresolved.

### D25. Consolidated to one eval runner
**Decision:** Deleted the earlier `eval/evaluate.py` + `labeled_sample.csv`; `run_normalization_eval.py`
is now the single runner. Its `--embed <τ>` and `--no-embeddings` flags already cover the ablations
`evaluate.py` existed for. The 2 of 50 `labeled_sample.csv` rows not already in the golden set
(`scikitlearn`, one nonsense negative) were merged into `build_golden.py`.
**Why:** D20 kept both "alongside" as a temporary measure; two runners with overlapping purpose is
ambiguous about which is canonical (the follow-up's point). One golden set, validated by its
builder, one runner with the ablation flags folded in. README now points at the one runner.

### D26. Git + CI: fast unit gate per-PR, heavy accuracy eval nightly
**Decision:** Initialised git at the `Skill_Delta` root and wired two workflows. `ci.yml` (push +
PR) installs core+dev+api **without** torch and runs the fast unit suite (fake embedder) — the
required per-PR gate. `nightly.yml` (schedule + manual dispatch) installs embeddings, builds the
full ESCO vocabulary, caches the ~420 MB model, and runs the real-model tests, the golden
`--ci-gate` accuracy gates, and `--sweep`.
**Why this split, contra the follow-up's "run `--ci-gate` per-PR":** the accuracy eval needs the
full 13.9k-skill DB *with* embeddings and the 420 MB model — a multi-minute build unsuitable for
every PR. The follow-up's own note flags this ("the eval needs the model… decide"), and its Part-6
guidance already puts embedding tests and `--sweep` on nightly. So the accuracy gate rides with
them. **No secret is required** — the embedder is local (sentence-transformers), so `--ci-gate`
runs fully offline once the model cache is warm; there is no API key to configure. The per-PR gate
still exercises the load-bearing machinery (denylist, compound guard, taxonomy_gap, base_form)
deterministically.
**Alternatives:** commit the 78 MB embedded DB so per-PR eval is cheap (rejected — a large binary
in git history, and it goes stale vs the import); run `--ci-gate --no-embeddings` per-PR (rejected —
disables Tier 3, so it wouldn't gate the numbers that matter).
