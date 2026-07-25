# Resume Parsing Pipeline — Development Specification

Scope: everything from "user uploads a file" to "typed, validated, grounded `ParsedResume` persisted, with skills pushed through the normalization cascade into `user_skills`." Depends on the normalization layer (already built). Produces the data every downstream feature consumes.

## 0. Pipeline overview & module layout

```
upload → validate file → extract text (layout-aware, OCR fallback)
       → LLM structured extraction (Pydantic-constrained, retry on validation error)
       → grounding check → persist ParsedResume
       → normalize raw skills → upsert user_skills → emit user_events row
```

Suggested layout — keep stages as separate modules with pure-ish functions so each is testable in isolation:

```
app/parsing/
  ingest.py        # file validation, storage, dispatch by type
  extract_text.py  # pdf/docx/ocr text extraction → ExtractedDocument
  schemas.py       # ParsedResume + sub-models (single source of truth)
  llm_extract.py   # the constrained LLM call + retry loop
  grounding.py     # post-hoc verification against source text
  persist.py       # DB writes: resumes row, user_skills upsert, event emit
  pipeline.py      # orchestration; the only module the API/worker imports
```

The whole pipeline runs as a **background job** (Celery/RQ task), never in a request handler: the API's upload endpoint stores the file, enqueues, and returns a `resume_id` with `status: processing`; the client polls `GET /resumes/{id}` (or receives a websocket/SSE event) until `status: parsed | failed`. Statuses: `uploaded → extracting → llm_parsing → grounding → normalizing → parsed`, or `failed` with a machine-readable `failure_reason`. Persist status transitions on the `resumes` row — the frontend progress UI reads them, and they make production debugging trivial.

## 1. Ingestion (`ingest.py`)

Accept `.pdf` and `.docx`. Enforce before anything else: max size 10 MB; extension AND magic-bytes check (`%PDF-` prefix / PK zip header for docx — don't trust filenames); reject password-protected PDFs with a clear failure_reason (`pypdf` or PyMuPDF can detect encryption cheaply). Store the original file (Supabase storage or local volume in dev) and create the `resumes` row (`file_url`, `user_id`, `status='uploaded'`, sha256 of file bytes for dedupe — same hash for same user short-circuits to the previous parse).

## 2. Text extraction (`extract_text.py`)

Primary: **PyMuPDF** (`fitz`) with `page.get_text("blocks")` — blocks come with coordinates, which is what makes multi-column resumes come out in sane order (sort blocks by column then vertical position; a simple heuristic — cluster block x-origins into 1–2 columns — covers real resumes). Fallback trigger: if total extracted text < ~200 chars for a ≥ 1-page PDF, treat as scanned → render pages to images (`page.get_pixmap(dpi=200)`) → `pytesseract`. For `.docx`: `python-docx`, walking paragraphs AND tables (resumes love tables; `doc.paragraphs` alone silently drops table content — this is the classic docx bug, write a test for it).

Output a typed intermediate:

```python
class ExtractedDocument(BaseModel):
    text: str                    # full text, reading order
    page_count: int
    extraction_method: str       # 'pymupdf' | 'ocr' | 'docx'
    char_count: int
    warnings: list[str]          # e.g. 'low_text_density_page_2'
```

Cap `text` at ~30k chars (log + truncate with a warning beyond that — a 30-page "resume" is an outlier to handle gracefully, not optimize for).

## 3. Schema (`schemas.py`)

Use the `ParsedResume` model from the build guide (ExperienceEntry / EducationEntry / ProjectEntry / raw_skills / years_of_experience_estimate). Implementation notes that matter:

- Nearly everything `Optional` with defaults — required fields force hallucination.
- `Field(description=...)` on every field; the descriptions are per-field prompts injected into the JSON Schema. Iterate on them like prompts. The single most important one: `raw_skills` must say *"verbatim as written in the resume — do not expand, correct, or canonicalize abbreviations."* Canonicalization is the normalization layer's job; if the LLM pre-normalizes, the grounding check breaks and tier metrics lie.
- Dates as strings (`"YYYY-MM"` or `"present"`) with a Pydantic `field_validator` that checks format — not `date` types, which choke on "Summer 2023". Add a model-level validator: if both dates present, start ≤ end; on violation raise, which feeds the retry loop.
- Add `parser_version: str` constant persisted alongside output — bump it whenever schema or prompt changes so old rows are identifiable and re-parseable.

## 4. LLM extraction (`llm_extract.py`)

Mechanics: attach the schema via the provider's structured-output mechanism — with the Anthropic API, define a tool whose `input_schema` is `ParsedResume.model_json_schema()` and force it with `tool_choice`; the tool's input IS the parse. (The Instructor library wraps this pattern including retries; using it is fine — hand-rolling is also fine and educational. Pick one, don't do both.)

- `temperature=0`. System prompt is short — the schema does the heavy lifting: role ("extract structured data from this resume text; only include information explicitly present; leave fields null/empty when absent"), plus two or three known-failure instructions accumulated over time.
- **Validation-retry loop:** parse response → `ParsedResume.model_validate()` → on `ValidationError`, re-call with the error text appended ("your previous output failed validation: {errors}; correct and re-emit"). Max 2 retries, then `status=failed, failure_reason='llm_validation'`. Log every retry with the error — retry-rate is a health metric worth graphing later.
- Robustness details: honor the API's max-token limit (a dense resume can produce a long parse — set `max_tokens` generously, e.g. 8k); catch and map provider errors (rate limit → task retry with backoff; overloaded → same; auth/4xx → fail fast). Record `input_tokens`/`output_tokens` from the response on the resumes row — cost visibility from day one.
- Wrap the provider behind a thin interface (`LLMExtractor` protocol) so tests inject a fake and a future provider swap is one file.

## 5. Grounding check (`grounding.py`)

For each extracted leaf string (company, title, institution, every raw_skill, name, email), verify it appears in `ExtractedDocument.text` via `rapidfuzz.fuzz.partial_ratio(value.lower(), text.lower()) >= 90`. Policy per field class: **drop** ungrounded raw_skills (silently inventing skills is the worst failure — it poisons the entire gap analysis); **flag** ungrounded experience/education strings (keep, but record in a `grounding_warnings` list persisted with the parse — OCR noise makes hard-dropping too aggressive); numeric fields (`years_of_experience_estimate`) are exempt — they're legitimately inferred, not quoted. Emit a `grounding_score` (fraction of leaf strings grounded) on the resumes row; a low score is a review signal.

Performance note: `partial_ratio` over a 30k-char haystack per field is fine at resume scale (dozens of fields); don't prematurely optimize, but do lowercase the haystack once.

## 6. Persistence & normalization handoff (`persist.py`)

On success, in one transaction: update `resumes.parsed_json` (full ParsedResume dump), `status='parsed'`, `grounding_score`, token counts, `parser_version`. Then run every grounded raw skill + each entry's `skills_mentioned` through `normalize_batch()`; upsert `user_skills(user_id, skill_id, evidence_score, source='resume')`. Evidence score at this stage uses the guide's Stage-3 recipe (0.5 base for skills-list-only, +0.3 if inside an experience/project entry, +0.1 most-recent role, +0.1 multi-entry) — implement it here as a pure function `compute_evidence(parsed: ParsedResume) -> dict[skill_id, float]` because the matching engine will import the same function. Unresolved skills flow to the queue automatically (already built). Finally emit `user_events(event_type='resume_parsed', entity_id=resume_id)` — the append-only log starts now, per the PRD.

Re-upload semantics: a user re-uploading replaces their active resume's derived `user_skills` rows (delete-and-reinsert for `source='resume'` only — never touch `self_reported` rows), keeping prior `resumes` rows for history.

## 7. API surface

```
POST /api/resumes            multipart upload → 202 {resume_id, status}
GET  /api/resumes/{id}       → {status, failure_reason?, grounding_score?, parsed?: ParsedResume}
GET  /api/resumes/{id}/skills → normalized user_skills w/ evidence + normalization method (explainability)
```

Auth-scoped: a user can only see their own rows. FastAPI response models come free from `schemas.py` — same Pydantic classes, one source of truth.

## 8. Tests & evals for THIS pipeline

Same two-layer philosophy as the normalization spec.

**Unit tests (fake LLM):** extraction — a fixtures folder with a two-column PDF, a scanned PDF (assert OCR path taken via `extraction_method`), a docx *with a table* (assert table text present), an encrypted PDF (assert clean failure), a .txt renamed to .pdf (assert magic-byte rejection). LLM loop — fake extractor returning invalid-then-valid JSON (assert exactly one retry, then success), always-invalid (assert failure after max retries with correct reason), provider rate-limit exception (assert task retry scheduled). Grounding — synthetic ParsedResume with one invented skill against known source text (assert dropped + score reflects it); invented company (assert kept + warning). Persistence — evidence function unit-tested against constructed ParsedResume objects covering every bonus branch; re-upload replaces resume-sourced user_skills but preserves self_reported.

**Eval set:** `evals/resumes/` with 15–25 real-ish resumes (your own, friends' anonymized, plus public samples — vary layouts: single/two-column, tables, scanned, docx) and a hand-labeled `expected/<name>.json` for each: the reference ParsedResume, or minimally the reference `raw_skills` list + experience count + education count. Runner reports per-resume and aggregate: **skill extraction precision/recall** (extracted-and-grounded skills vs labeled skills, compared post-normalization so "JS" vs "JavaScript" doesn't count as a miss), section counts correct, grounding drop rate, mean tokens + estimated cost per parse, p50/p95 latency. Gates to start with: skill recall ≥ 0.85, skill precision ≥ 0.90, zero crashes across the fixture set. Because this eval spends real LLM tokens, it runs on demand and nightly — not per-PR; per-PR runs use the fake extractor and cover the machinery only.

## 9. Definition of done

Upload→parsed works end-to-end from the API for pdf (text), pdf (scanned), and docx; all failure paths return machine-readable reasons; every parse leaves status history, grounding_score, token counts, and parser_version on the row; skills land in user_skills with evidence scores and normalization methods visible via the API; unresolved strings appear in the queue; the eval runner reports ≥ 0.85 recall / ≥ 0.90 precision on the labeled set; and unit tests run < 30s with zero network calls.
