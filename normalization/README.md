# Skill Delta — Normalization Cascade

The first layer of Skill Delta: an **entity-linking** component that maps messy skill
strings (`"JS"`, `"react js"`, `"sklearn"`, `"k8s"`, `"C++"`) onto canonical skill IDs in a
controlled vocabulary. Every downstream feature — résumé/job matching, gap analysis,
learning paths, market intelligence — operates on these canonical IDs, not raw strings, so
this layer is the foundation the rest of the system is built on.

```
raw string ──▶ ① exact ──▶ ② fuzzy ──▶ ③ embedding ──▶ ④ unresolved queue
              (clean/     (rapidfuzz    (sentence-      (human review)
               squash)     ≥ 92)         transformers
                                         cosine ≥ τ)
```

The public contract is exactly the guide's:

```python
from skilldelta_norm import normalize
normalize("react js")
# NormalizedSkill(skill_id=…, canonical_name='React', method='exact', confidence=1.0,
#                 raw='react js', matched_on='react js', category='framework', …)
normalize("qwlkkj")          # -> None  (and the string is enqueued for review)
```

---

## The cascade

Each raw string is run through four tiers, cheapest first. The tier that matched and a
confidence score are recorded on every result (this powers the downstream "why?" view).

| # | Tier | Technique | Confidence | Catches |
|---|------|-----------|------------|---------|
| 1 | **exact** | `clean`/`squash` key hit vs canonical names + aliases | `1.0` | `JS`, `react js`, `node.js`, `C++`, `k8s` |
| 2 | **fuzzy** | rapidfuzz `token_sort_ratio ≥ 92`, minus a denylist | `score/100` | typos: `kubernets`, `javascrit` |
| 3 | **embedding** | cosine of `all-mpnet-base-v2` vectors `≥ τ` | `cosine` | lexical/semantic near-misses fuzzy drops: `dockr` |
| 4 | **unresolved** | — | — | everything else → `unresolved_skills` for review |

Two deliberate correctness choices, both learned from bugs during the build (see
`.docs/DECISIONS.md`):

- **Text cleaning preserves operators.** `C++`, `C#`, `F#` are never collapsed to `c`/`f`;
  only *internal* separators are squashed, so `node.js` / `node js` / `nodejs` unify.
- **Guard rails against confidently-wrong matches.** A high fuzzy cutoff plus an explicit
  denylist stops the classic `Java → JavaScript` false match — and the denylist guards the
  *embedding* tier too, so a loose cosine can't sneak the same bad pair through (see
  `DECISIONS.md` D14).

---

## The review loop (tier 4)

Tier 4 isn't a dead-letter box — it's a **human-in-the-loop loop**, and closing it is how the
taxonomy improves with use instead of freezing at import time. Every string the cascade can't
resolve is upserted into `unresolved_skills` (deduped by cleaned key, with a count and the
nearest-miss tier/score for reviewer context). A reviewer then drains the queue three ways:

| action | effect |
|--------|--------|
| **alias** | attach the string to an existing skill as a new alias |
| **new skill** | create a new canonical skill from it (optionally with a Tier-3 embedding) |
| **reject** | mark it junk (a typo of nothing, a non-skill) |

Resolutions are an **audit trail, not a delete**: the queue row is stamped in place
(`status` / `resolution` / `resolved_skill_id` / `resolved_at`) so you can see — and measure —
how every string was handled. And a resolution **takes effect immediately**: the resolvers
hot-update the in-memory index, so the next `normalize()` call matches the string with no
restart (`DECISIONS.md` D12–D13).

```bash
# CLI  (from normalization/, inside the venv)
python scripts/review.py stats                       # {'pending': 12, 'resolved': 3, ...}
python scripts/review.py list                         # queue, most-frequent first
python scripts/review.py search kuber                 # find a target skill id to attach to
python scripts/review.py alias  "langchain" 13918     # -> alias of skill 13918
python scripts/review.py new    "langchain" "LangChain" --category tech [--embed]
python scripts/review.py reject "asdfqwer"
```

The same actions are exposed over HTTP (`POST /unresolved/resolve`) and in a no-build admin
page at **`/review`** — a list of pending strings with attach / create / reject controls and a
skill-id finder.

---

## Vocabulary

Seeded from **ESCO v1.1.1** (~13.9k skills, ~99k aliases) via the clean, scriptable
[`tabiya-tech/tabiya-open-dataset`](https://github.com/tabiya-tech/tabiya-open-dataset)
mirror, then augmented with a curated **tech supplement** (`scripts/tech_supplement.json`)
for the short/colloquial names ESCO lacks (`js`, `sklearn`, `k8s`, `html5`, …).

> **This service uses the ESCO classification of the European Commission.**
> ESCO is reusable under Commission Decision 2011/833/EU; this attribution is required.

---

## Quickstart

```bash
# from normalization/  (Windows PowerShell paths shown; bash equivalents work too)
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe -m pip install -e .

# build the vocabulary DB (downloads ESCO CSV + the ~420MB embedding model on first run)
./.venv/Scripts/python.exe scripts/import_esco.py --reset          # add --no-embeddings to skip Tier 3
# or, to (re)build only the embeddings later:
./.venv/Scripts/python.exe scripts/build_embeddings.py

# use it
./.venv/Scripts/python.exe -m skilldelta_norm "react js" "sklearn" "k8s" "C++" "dockr"
./.venv/Scripts/python.exe -m pytest -q                            # unit tests (fake embedder, <1s)
./.venv/Scripts/python.exe -m pytest -m embedding                  # + real-model semantic tests
./.venv/Scripts/python.exe eval/run_normalization_eval.py          # golden-set accuracy report

# minimal web UI + JSON API
./.venv/Scripts/uvicorn.exe app.main:app --reload                 # http://127.0.0.1:8000
```

`POST /normalize` accepts `{"raw": "react js"}` or `{"raws": ["js","sklearn"]}`;
`GET /unresolved?status=pending` shows the review queue; `POST /unresolved/resolve` drains it
(`{"cleaned": "...", "action": "alias|new_skill|reject", ...}`); the **`/review`** page is a UI
over both; `GET /healthz` reports vocabulary size.

---

## Testing & evaluation

Two separate layers, per [`.docs/normalization-tests-and-evals.md`](../.docs/normalization-tests-and-evals.md) —
**unit tests** verify the machinery deterministically; **evals** measure accuracy against
labeled ground truth. A threshold tweak should never break a unit test, and a refactor should
never silently move an eval number.

**Unit tests** (`tests/`, `pytest`): the spec's cleaning + per-tier suite runs against a
~25-skill in-memory fixture with a fake embedder — **125 tests, ~1s**, no model or network.
Semantic-correctness tests that need the real 420 MB model are marked `@pytest.mark.embedding`
and deselected from the fast run (`pytest -m embedding` runs them).

**Golden eval** (`eval/run_normalization_eval.py`): runs `normalize()` over the **full 13.9k-skill
taxonomy** against a hand-labeled golden set (`eval/normalization_golden.csv`, 205 rows, spec
columns + a dev/test split) and reports accuracy / precision / recall, a per-tier and
per-category breakdown, and **every failure**, writing a JSON artifact to `eval/results/`. The
labels are emitted by `eval/build_golden.py`, which validates every `expected_canonical` against
the DB (no label points at a non-existent skill) and every `taxonomy_gap` row as genuinely
absent. It has ablation flags too: `--embed <τ>` overrides the embedding threshold and
`--no-embeddings` runs exact+fuzzy only.

Current numbers (fuzzy≥92, embed≥0.55):

| | accuracy | precision | recall | exact / fuzzy / embedding acc |
|---|---|---|---|---|
| full set (205) | 0.969 | 0.982 | 0.982 | 1.000 / 1.000 / 0.842 |
| held-out test split (39) | 0.974 | 1.000 | 0.969 | 1.000 / 1.000 / — |

Two things the set is built to surface:

- **Adversarial edges pass.** Résumé artifacts — parentheticals (`Python (advanced)`), versions
  (`React 18`), header contamination (`Technical Skills: Python`) — all resolve via a Tier-1
  `base_form` fallback that strips the qualifier; and `/`-compounds follow a policy (`DECISIONS.md`
  D23): a single named concept (`CI/CD`) resolves, but a multi-skill string (`HTML/CSS`,
  `AWS/GCP/Azure`) is refused rather than silently collapsed to one arbitrary half.
- **The embedding tier's residual false-accepts.** At 0.55 it precision-drops to 0.842 because a
  few resume-fluff phrases (`detail oriented`, `cross functional teams`) embed ≥0.55 to ESCO
  action-competences. Excluding ESCO's *transversal* branch from the semantic index (`DECISIONS.md`
  D21) removed the transversal case cleanly (0 true positives lost); the rest are sector-specific
  competences that overlap in cosine with wanted competence targets (`Excel`→"use spreadsheets
  software"), so no index filter or global threshold separates them — see D21/D19. Still clears
  the spec's CI gates (accuracy≥0.90, dangerous_short=1.00, false_accepts=3≤5).

```bash
python eval/run_normalization_eval.py --sweep          # tune fuzzy/embed against the golden set
python eval/run_normalization_eval.py --split test     # report on the held-out split
python eval/run_normalization_eval.py --no-embeddings  # exact+fuzzy ablation
python eval/run_normalization_eval.py --ci-gate        # exit non-zero if a gate fails (for CI)
python eval/build_golden.py                            # regenerate + revalidate the golden CSV
```

---

## Layout

```
src/skilldelta_norm/
  text.py        clean()/squash() canonicalization (operator-safe)
  models.py      NormalizedSkill, MatchMethod  (the contract)
  db.py          SQLite schema + migration + access (mirrors the guide's Postgres DDL)
  store.py       in-memory index: exact dicts, fuzzy list, embedding matrix (+ live updates)
  embeddings.py  lazy sentence-transformers wrapper
  denylist.py    dangerous pairs (guards fuzzy + embedding tiers)
  cascade.py     normalize() — the four tiers
  review.py      tier-4 resolvers: alias / new_skill / reject (+ live index update)
  indexing.py    embedding builder (shared by scripts)
scripts/         import_esco.py, build_embeddings.py, review.py, tech_supplement.json
eval/            run_normalization_eval.py + normalization_golden.csv + build_golden.py + results/
app/             main.py — minimal FastAPI: normalize + review API + two HTML pages
tests/           text / db / cascade / review / api + test_normalization.py (spec Part 1;
                 ~25-skill fixture, fake embedder, real-model tests behind -m embedding)
```

---

## Storage & the pgvector path

Runs on local **SQLite** with zero external infra: embeddings are stored as float32 BLOBs
and Tier-3 similarity is an in-process NumPy cosine over a matrix loaded at startup. At
~14k skills this is sub-10ms, so pgvector's ANN index buys nothing yet. The schema mirrors
the guide's Postgres DDL, so the port is mechanical: swap the `embedding` BLOB for
`VECTOR(768)` and the NumPy scan for a pgvector `<=>` query — no other code changes.

## Known limitations / next steps

- **Embedding threshold needs a bigger labeled set to tune the tail.** τ=0.55 was set from
  a clean measured gap (semantics 0.58–0.65 vs gibberish ~0.35). The golden set is now 205
  rows; the residual soft-skill false-accepts (D21/D19) want ≥250 rows from real résumé parses
  before re-tuning — `run_normalization_eval.py --sweep`/`--embed` is built for that sweep.
- **Batch efficiency.** `normalize_many()` batches the embedding pass; ingesting thousands
  of job postings (market layer) would additionally want cached encodes / a batch API.
- **Review loop is built; hardening is next.** Tier 4 now has CLI + API + a `/review` UI that
  promotes entries to aliases/new skills or rejects them, hot-updating the live index
  (`DECISIONS.md` D12–D16). Skills added via `new` without `--embed` are exact-only until
  `build_embeddings.py --missing-only` back-fills their vector. Still open: auth on the
  mutating endpoints (unauthenticated — fine locally, not for a shared deploy) and bulk/undo
  actions.

See [`.docs/DECISIONS.md`](../.docs/DECISIONS.md) for every tradeoff and why it was made.
