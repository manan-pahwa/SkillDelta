# Skill Delta — Technical Build Guide

A feature-by-feature implementation reference for rebuilding Skill Delta as a portfolio-grade learning platform. Each section covers the architecture, the concrete implementation approach, the pitfalls, and what to read before building.

---

## 1. Resume Parsing — LLM Constrained to a Pydantic Schema

### The concept

The core idea is called **structured output** (or structured extraction). Instead of asking an LLM "parse this resume" and getting free-form text back, you define a strict schema for what you want, and the LLM is *constrained* to emit JSON that conforms to it. Pydantic is the Python library that defines the schema, validates the output, and turns it into typed Python objects. The flow is:

```
PDF file
  → layout-aware text extraction (pdfplumber / PyMuPDF)
  → (OCR fallback via Tesseract if the PDF is image-based)
  → LLM call with the Pydantic schema attached as the required output format
  → JSON response
  → Pydantic validation (retry the LLM call on validation failure)
  → grounding check (verify extracted values actually appear in the source text)
  → typed ParsedResume object → database
```

Two things make this "constrained" rather than hopeful. First, modern LLM APIs support enforced structured output: Anthropic's API does this through tool use (you define a "tool" whose input schema is your JSON Schema, and the model must fill it), and OpenAI has a `response_format` with strict JSON Schema mode. Pydantic models export their JSON Schema directly via `Model.model_json_schema()`, so your Pydantic class *is* the contract. Second, validation gives you a feedback loop: if the model returns something malformed, Pydantic raises a `ValidationError` and you re-prompt the model with the error message included — this "validate and retry" loop is the standard production pattern, and the **Instructor** library packages exactly this loop for you.

### The schema

Design the schema to be forgiving about what resumes actually contain — almost everything should be `Optional`, because forcing required fields makes the model hallucinate to satisfy the schema. A solid starting point:

```python
from pydantic import BaseModel, Field
from typing import Optional
from datetime import date

class ExperienceEntry(BaseModel):
    company: str
    title: str
    start_date: Optional[str] = Field(None, description="YYYY-MM if determinable")
    end_date: Optional[str] = Field(None, description="YYYY-MM, or 'present'")
    bullets: list[str] = Field(default_factory=list)
    skills_mentioned: list[str] = Field(
        default_factory=list,
        description="Technologies/skills explicitly named in this role's text"
    )

class EducationEntry(BaseModel):
    institution: str
    degree: Optional[str] = None
    field_of_study: Optional[str] = None
    graduation_year: Optional[int] = None

class ProjectEntry(BaseModel):
    name: str
    description: Optional[str] = None
    skills_mentioned: list[str] = Field(default_factory=list)

class ParsedResume(BaseModel):
    full_name: Optional[str] = None
    email: Optional[str] = None
    location: Optional[str] = None
    summary: Optional[str] = None
    experience: list[ExperienceEntry] = Field(default_factory=list)
    education: list[EducationEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    raw_skills: list[str] = Field(
        default_factory=list,
        description="Every skill/technology mentioned anywhere, verbatim as written"
    )
    years_of_experience_estimate: Optional[float] = None
```

Two deliberate choices worth noting in your README later: `skills_mentioned` lives *inside* each experience/project entry as well as in the flat `raw_skills` list, because knowing **where** a skill appears (a job vs. a projects section vs. a skills laundry list) lets you weight it later — a skill used in two jobs is stronger evidence than one listed once. And every skill is captured *verbatim* ("React.js", "js", "ReactJS" all kept as written) because canonicalization is the normalization layer's job (Section 2), not the parser's. Keeping those concerns separate is good pipeline design.

### The Field descriptions are prompts

A detail people miss: the `description` on each `Field` is injected into the JSON Schema the model sees, so those descriptions are effectively per-field prompts. "Every skill mentioned anywhere, verbatim as written" materially changes model behavior versus a bare `list[str]`. Iterate on descriptions like you'd iterate on prompts.

### Hallucination control: the grounding check

Schema conformance guarantees *shape*, not *truth* — a model can emit perfectly valid JSON containing a company that isn't in the resume. The defense is a post-validation grounding pass: for each extracted string value, verify it appears (fuzzy match, e.g., `rapidfuzz.partial_ratio > 90`) in the source text. Flag or drop anything ungrounded. This is cheap, catches the embarrassing failures, and — importantly for your portfolio — is exactly the kind of thing you describe in the README to show you understand LLM failure modes. Combine with `temperature=0` for extraction calls.

### Text extraction details

Use `pdfplumber` or `PyMuPDF` (fitz) — both preserve positional information, which matters for two-column resumes where naive extractors interleave the columns into gibberish. PyMuPDF is faster; pdfplumber gives finer layout control. Detect scanned PDFs by checking whether extraction returns near-zero text, then fall back to OCR (`pytesseract` over page images rendered by PyMuPDF). Also accept `.docx` via `python-docx` — trivial to add and doubles your input coverage.

An alternative worth knowing exists: multimodal models (Claude, GPT-4o) accept PDFs/images directly, so you can skip text extraction entirely and send page images. It handles weird layouts well but costs more per parse and makes grounding checks harder. Reasonable as a fallback tier; document that you considered it.

### What to read

- Pydantic docs, especially "Models" and "JSON Schema" sections — pydantic.dev
- **Instructor** library docs (python.useinstructor.com) — the retry-on-validation-error pattern; even if you hand-roll it, read how they do it
- Anthropic docs: "Tool use" and structured outputs guides (docs.claude.com) — how schema enforcement actually works at the API level
- OpenAI "Structured Outputs" guide — for comparison; understanding *both* vendors' mechanisms is interview-ready knowledge
- pdfplumber and PyMuPDF GitHub READMEs — skim the extraction examples
- Search term for the underlying technique: "constrained decoding" — this is *how* strict JSON mode works internally (the sampler masks tokens that would violate the grammar), and knowing it exists is a great depth signal

---

## 2. Skill Normalization Layer

### The concept

This is an **entity linking** problem: mapping messy surface strings ("JS", "Javascript", "react js", "scikit learn", "sklearn") onto canonical entities in a controlled vocabulary. It is the single highest-leverage component in your system because every downstream feature — matching, gap analysis, learning paths, market intelligence — operates on canonical skill IDs, not raw strings.

### Choose a taxonomy (don't invent one)

- **ESCO** (European Skills, Competences, Qualifications and Occupations) — free, downloadable as CSV/RDF, ~13,000+ skills with alternative labels (aliases) already included. The alternative labels are gold: they're a pre-built alias table.
- **Lightcast Open Skills** — the industry-standard commercial taxonomy has an open tier with a large skill list; check current API terms.
- **O*NET** — US Department of Labor; strong on occupations, coarser on individual tech skills.

Recommendation: seed your database from **ESCO** (best free alias coverage), then add a supplemental table of tech-specific skills ESCO misses or lags on (new frameworks appear faster than taxonomy updates). Your schema:

```sql
CREATE TABLE skills (
    id            SERIAL PRIMARY KEY,
    canonical_name TEXT NOT NULL,        -- "JavaScript"
    category      TEXT,                  -- "programming_language"
    esco_uri      TEXT,                  -- provenance link, nullable
    embedding     VECTOR(768)            -- pgvector, embedding of canonical name + description
);

CREATE TABLE skill_aliases (
    id        SERIAL PRIMARY KEY,
    skill_id  INT REFERENCES skills(id),
    alias     TEXT NOT NULL,             -- "JS", "ECMAScript", "Javascript"
    UNIQUE(alias, skill_id)
);
```

### The matching cascade

Normalize each raw extracted skill through tiers, cheapest first, and record *which tier matched* plus a confidence score (this powers your explainability view later):

1. **Exact match** after case-folding and light cleanup (strip punctuation, collapse whitespace, normalize ".js"/"js" suffixes) against canonical names and aliases. Catches the majority.
2. **Fuzzy match** with `rapidfuzz` (e.g., `token_sort_ratio ≥ 92`) against the alias table. Catches typos and word-order variants ("learning machine" nobody writes, but "node js" vs "nodejs" yes). Keep the threshold high — fuzzy matching's failure mode is confidently wrong matches like "Java" → "JavaScript", so add a small manual denylist of known dangerous pairs.
3. **Embedding similarity**: embed the raw string with a sentence-transformers model (`all-mpnet-base-v2` is the reliable default; the BGE/E5 families benchmark higher — check the MTEB leaderboard) and run cosine similarity against precomputed embeddings of all canonical skills via pgvector. Accept above ~0.75–0.85 (tune on labeled examples). This is what catches "statistical modeling" → "Statistics" and other semantic variants no string method finds.
4. **Unresolved queue**: anything below threshold lands in an `unresolved_skills` table for periodic manual review — you either add it as a new alias, a new skill, or junk. This human-in-the-loop loop is how your taxonomy improves with use, and describing it shows systems maturity.

```python
def normalize(raw: str) -> NormalizedSkill | None:
    cleaned = clean(raw)
    if hit := exact_lookup(cleaned):
        return NormalizedSkill(hit.skill_id, method="exact", confidence=1.0)
    if hit := fuzzy_lookup(cleaned, threshold=92):
        return NormalizedSkill(hit.skill_id, method="fuzzy", confidence=hit.score/100)
    if hit := embedding_lookup(cleaned, threshold=0.80):
        return NormalizedSkill(hit.skill_id, method="embedding", confidence=hit.cosine)
    enqueue_unresolved(raw)
    return None
```

### Evaluation (the portfolio differentiator)

Hand-label 200–300 raw skill strings → correct canonical IDs. Measure the cascade's precision/recall, and report per-tier accuracy. Tune fuzzy and embedding thresholds *against this set* rather than by vibes. A README table like "normalization: 0.94 precision / 0.89 recall on a 250-string labeled set; embedding tier contributes 11% of matches at 0.86 precision" is the kind of artifact that makes engineers take the project seriously.

### What to read

- ESCO portal (esco.ec.europa.eu) — download the skills CSV, inspect `preferredLabel` vs `altLabels`
- rapidfuzz docs — the difference between `ratio`, `partial_ratio`, `token_sort_ratio`
- sentence-transformers docs (sbert.net) — "Semantic Textual Similarity" section
- pgvector GitHub README — index types (HNSW vs IVFFlat) and when you need one (at your scale, exact search is fine; knowing *why* is the point)
- Search terms: "entity linking", "MTEB leaderboard" (embedding model comparison)

---

## 3. Chrome Extension — Screenshot-Based Job Extraction

### The concept and an honest design note

The user flow you want: user is on any job posting page → clicks your extension → captures the posting → your backend extracts a structured job object from the image using a vision-capable LLM → gap analysis runs against their stored resume. This works, and it's a genuinely good demo ("works on *any* site, even ones that block scraping") — but build it as a **two-tier capture strategy**, because the extension already has access to something better than pixels: the page's DOM text.

- **Tier 1 — DOM text capture (default):** a content script grabs the page's visible text (or the main content region), sends *text* to your backend, and your existing structured-extraction pipeline (same pattern as resume parsing, different Pydantic schema) parses it. Cheaper, faster, no OCR errors, and the grounding check works.
- **Tier 2 — screenshot capture (fallback + wow factor):** for pages where text capture fails (canvas-rendered content, PDFs embedded in viewers, logged-out walls showing partial content) or when the user explicitly selects a region, capture an image and send it to a **vision LLM** (Claude or GPT-4o) with the same job schema attached via structured output. Vision LLMs read text in images far better than classic OCR and understand layout ("Requirements" section vs "Benefits" section), so you do NOT need Tesseract here — the model is the OCR.

Shipping both, defaulting to the cheap one, and explaining the tradeoff is a much stronger engineering story than screenshot-only.

### Extension mechanics (Manifest V3)

Key APIs and moving parts:

- `chrome.tabs.captureVisibleTab()` — captures the visible viewport as a PNG data URL. Requires `activeTab` permission (prefer this over broad `<all_urls>` host permissions — better for privacy and for Chrome Web Store review).
- **Region selection:** inject a content script that draws a full-page overlay div; user drags a rectangle; you crop the captured image to that rect using an offscreen canvas. (Classic pattern — study how open-source screenshot extensions like "GoFullPage" structure this.)
- **Full-posting capture when it scrolls:** either programmatically scroll and stitch multiple `captureVisibleTab` shots (fiddly: fixed headers duplicate; you crop them out), or sidestep stitching entirely by preferring Tier 1 DOM text for long postings. Recommended: don't build stitching in v1.
- **Architecture:** content script (overlay + DOM text extraction) ↔ background service worker (capture, API calls) ↔ popup UI (login state, "Analyze this job" button, result link). Message passing via `chrome.runtime.sendMessage`.
- **Auth from the extension:** user logs into your web app; extension obtains a token. Simplest robust pattern: extension opens your web app's login page, and the app hands the extension a short-lived JWT via `chrome.identity` or a redirect your extension listens for; store it in `chrome.storage.session`. Send it as a Bearer header to your FastAPI backend. Configure CORS on the backend to allow your extension's origin (`chrome-extension://<id>`).

### The job schema

```python
class ParsedJob(BaseModel):
    title: Optional[str] = None
    company: Optional[str] = None
    location: Optional[str] = None
    salary_min: Optional[int] = None
    salary_max: Optional[int] = None
    salary_currency: Optional[str] = None
    required_skills: list[str] = Field(default_factory=list,
        description="Skills from required/must-have sections, verbatim")
    preferred_skills: list[str] = Field(default_factory=list,
        description="Skills from preferred/nice-to-have sections, verbatim")
    other_skills: list[str] = Field(default_factory=list,
        description="Skills mentioned elsewhere in the posting")
    years_experience_required: Optional[float] = None
    education_required: Optional[str] = None
    source_url: Optional[str] = None
```

The required/preferred/other split is the crucial part — it feeds the weighting in the matching engine. Both captured skills lists go through the same normalization cascade from Section 2.

### Pitfalls to plan for

Sending the auth token safely (never in URL params); image size limits (downscale/compress before upload — vision models don't need 4K); rate limiting per user on the extraction endpoint (it costs you money per call); and Chrome Web Store review, which scrutinizes permissions — keep them minimal and write a clear privacy note (screenshots may contain personal data; state that images are processed transiently and not stored, then actually build it that way).

### What to read

- Chrome for Developers: "Extensions / Manifest V3" overview, `chrome.tabs.captureVisibleTab`, content scripts, message passing, `chrome.storage`
- Anthropic docs: "Vision" (sending images) combined with tool use for structured output; OpenAI equivalent for comparison
- An open-source MV3 screenshot extension's source (search GitHub: "mv3 screenshot extension") for the overlay/crop pattern
- MDN: CORS — you will hit CORS issues between extension and backend; understand preflight requests before debugging them at 2am

---

## 4. The Hybrid Matching Engine — Full Detail

### Why not document similarity (recap, then the design)

Cosine similarity between whole documents gives one opaque number. Your product's value is an *actionable, ranked, explainable gap list*, so the engine is a **weighted set operation over canonical skill IDs** with embedding-assisted alignment and graph-based inference. Stages:

**Stage 1 — Canonicalize both sides.** Resume skills and job skills both pass through the Section 2 cascade. After this you have `R = {(skill_id, evidence)}` for the resume and `J = {(skill_id, weight)}` for the job. Most "matching algorithm" problems dissolve here — that's the point of the normalization layer.

**Stage 2 — Weight the job's skills.** Each job skill gets an importance weight from observable signals:

```
weight(s) = w_section * w_frequency * w_position
  w_section:   required=1.0, preferred=0.6, other=0.35
  w_frequency: 1 + 0.15 * (mentions - 1), capped at 1.45
  w_position:  1.1 if in title or first 20% of posting, else 1.0
```

These constants are starting points — the README should say "initial weights hand-tuned; see evaluation section," which is honest and normal.

**Stage 3 — Score the resume's evidence per skill.** A skill on a resume isn't binary either. Score evidence strength:

```
evidence(s) = base + used_in_experience_bonus + recency_bonus + multiplicity_bonus
  base 0.5 if only in a skills-list section
  +0.3 if mentioned inside an experience or project entry
  +0.1 if in the most recent role
  +0.1 if appears in 2+ distinct entries (capped)
```

This distinction — "listed" vs "demonstrably used" — is something real ATS keyword matching cannot do, and it's your headline technical claim.

**Stage 4 — Implication closure over the skill graph.** Before computing gaps, expand the resume's skill set using a directed **implication graph**: `scikit-learn → Python`, `Django → Python`, `React → JavaScript`, `Kubernetes → Docker (partial)`. If the resume shows scikit-learn, the user should not be told they're missing Python. Implementation: edges table `skill_implications(from_skill, to_skill, strength)` where strength ∈ (0,1]; implied evidence = source evidence × strength, take the max over all paths (compute with a capped-depth BFS, depth 2–3 is plenty). Where do edges come from? Same answer as the learning-path graph in Section 5 — curate a core set for your top ~300 tech skills, LLM-draft the long tail, human-verify. The two graphs share a table.

**Stage 5 — Gap computation and ranking.**

```
for each job skill s:
    match_strength(s) = evidence_after_closure(s)   # 0 if absent
    gap_score(s)      = weight(s) * (1 - match_strength(s))
rank gaps by gap_score descending
overall_match = Σ weight(s) * match_strength(s) / Σ weight(s)
```

Output three buckets for the UI: **strong matches** (match_strength ≥ 0.7), **partial** (skill present but weak evidence — "you list SQL but never show it used in a role"), and **gaps**, ranked. The partial bucket is a feature no naive matcher has: it tells users to strengthen their resume, not just learn new things.

**Stage 6 — Explainability record.** Persist, for every skill: which normalization tier matched it, the evidence components, the weight components, and the final scores. Your frontend renders "Why?" for any line item from this record. This is cheap to store and disproportionately impressive to demo.

### Handling the stragglers

Job skills that failed normalization (unresolved) shouldn't vanish — run direct embedding similarity between the raw job string and the resume's raw strings; above ~0.85, treat as matched with method="raw_embedding" and log it. Below, surface the raw string in the gap list flagged "unrecognized skill" so nothing silently drops.

### Evaluation

Build a labeled set: ~20 resume+job pairs where you hand-mark the true gaps. Report precision/recall of gap detection, and specifically measure how much Stage 4 (implication closure) reduces false-positive gaps — an ablation like "closure removed 31% of false gaps" is an excellent README artifact and mirrors how real ML systems are reported.

### What to read

- Search terms: "weighted set similarity", "knowledge graph inference", "ablation study" (for how to present the eval)
- Karen Spärck Jones's TF-IDF concept (short reads abound) — know it well enough to articulate *why* you went beyond it
- A couple of engineering blog posts from LinkedIn/Indeed on skills matching (search "LinkedIn skills graph engineering blog") — good context on how industry frames the same problem

---

## 5. Learning Path Generation — Graph-Based

### The model

Skills and their prerequisites form a **directed acyclic graph (DAG)**: an edge `A → B` means "A is a prerequisite of B" (Python → pandas → scikit-learn; HTML → CSS → JavaScript → React). Given a user's gap list, path generation is:

1. **Subgraph extraction:** take the gap skills, pull in their prerequisite ancestors (BFS backwards along edges), then *remove* every node the user already has (evidence above threshold from the matching engine — reusing Stage 3/4 data, which is why the pipeline shares one skill space).
2. **Cycle check:** validate the subgraph is acyclic (it must be, but your edge data is partly LLM-drafted, so verify — `networkx.find_cycle` or a DFS coloring check; on violation, drop the weakest edge and log it).
3. **Topological sort** to produce a valid learning order. Use **Kahn's algorithm** — it's BFS-based, naturally produces *levels* (all nodes with in-degree 0, then the next layer, and so on), and those levels are exactly your UI's "learn these in parallel, then move on" stages. This is a nicer fit than DFS-based toposort because the level structure is the product feature.
4. **Prioritization within levels:** when multiple orderings are valid, order by gap_score (from the matcher) and, later, by market demand (Section 6). This is where the graph algorithm and your product logic meet.

`networkx` does all of this in a few lines (`topological_generations` literally returns Kahn levels), but implement Kahn's yourself first in a well-tested module and mention both in the README — "hand-implemented with tests, verified against networkx" is a strong CS-fundamentals signal for a student profile.

### Where the graph comes from

The honest answer: no complete public prerequisite graph exists, so building one *is the project*. Three-source strategy:

- **Curated core (~200–400 edges):** hand-author the prerequisite edges for the mainstream tech stack. This is a few evenings and covers 90% of real usage.
- **LLM-drafted long tail:** for skills outside the core, prompt an LLM ("list direct prerequisites of X from this canonical skill list, with confidence") — constrained to your existing canonical skills so it can't invent nodes. Mark these edges `source='llm', verified=false`.
- **Verification loop:** review LLM edges before they go live (or ship them flagged, at lower strength). Same human-in-the-loop pattern as unresolved skills.

Schema (shared with the matcher's implication graph — one table, two uses):

```sql
CREATE TABLE skill_edges (
    from_skill INT REFERENCES skills(id),   -- prerequisite
    to_skill   INT REFERENCES skills(id),   -- dependent
    strength   REAL DEFAULT 1.0,
    source     TEXT,        -- 'curated' | 'llm' | 'esco'
    verified   BOOLEAN DEFAULT false,
    PRIMARY KEY (from_skill, to_skill)
);
```

### Attaching resources: retrieval, not generation

Per node, per level (beginner/intermediate/advanced), attach resources from a **curated, verified resource table** — never from free LLM generation, which fabricates URLs.

```sql
CREATE TABLE resources (
    id         SERIAL PRIMARY KEY,
    skill_id   INT REFERENCES skills(id),
    level      TEXT CHECK (level IN ('beginner','intermediate','advanced')),
    title      TEXT, url TEXT UNIQUE, provider TEXT,
    format     TEXT,          -- 'course' | 'docs' | 'video' | 'interactive' | 'project'
    est_hours  REAL,
    is_free    BOOLEAN DEFAULT true,
    last_checked TIMESTAMPTZ, http_ok BOOLEAN
);
```

Seed sources: freeCodeCamp, The Odin Project, MDN, official docs, CS50, Khan Academy, roadmap.sh, Coursera/edX audit tracks, quality YouTube playlists. Where the LLM *does* add value: composing the path narrative around retrieved resources — milestone descriptions, a capstone project suggestion per skill, ordering rationale — i.e., **RAG**: retrieval for facts, generation for structure. Run a nightly/weekly background job that HEAD-requests every URL and flags dead links (`last_checked`, `http_ok`); mentioning this job in the README shows you think about operational decay.

### Output shape

A generated roadmap is: ordered levels → each level has skills → each skill has (level-appropriate resources, est. hours, a milestone, optionally a mini-project). Persist the whole thing as a `roadmaps` row + `roadmap_items` rows so progress tracking (and gamification later) has stable IDs to attach completion state to.

### What to read

- Kahn's algorithm — CLRS §22.4 or any good writeup; implement before reading networkx's version
- networkx docs: `topological_generations`, `find_cycle`
- roadmap.sh — study their curated paths as informal ground truth for your core edges
- Search terms: "retrieval-augmented generation", "topological sort levels"

---

## 6. Market Intelligence Layer

### The concept

Answer, per skill: how in-demand is it, what does it pay, and is it rising or falling — then use that signal to (a) rank gaps by ROI and (b) render an explorable "skill market" view. Architecturally this is your first real **data pipeline**: scheduled ingestion → your existing extraction/normalization → aggregation → cached serving. It reuses everything you've already built, which is the elegant part.

### Data sources (compliant ones)

- **Adzuna API** — free developer tier; job postings with salary data, plus ready-made endpoints for salary histograms and regional stats. Your primary source.
- **USAJobs API** — fully open US federal postings with pay ranges; a stable, unthrottled secondary source.
- **BLS OEWS / O*NET** — authoritative US occupation-level wage data (annual, coarse-grained); good for grounding sanity checks ("does my computed median for data analysts resemble BLS?" — a great eval).
- **Stack Overflow Developer Survey** — raw data released annually; skill popularity and salary-by-technology. Static but rich; ingest once a year.
- Remote boards with open JSON endpoints (Remotive, Arbeitnow) as supplemental volume.

Check each API's current terms when you build; free tiers and endpoints change.

### The pipeline

```
[scheduled job, daily/weekly — Celery beat or APScheduler]
  → pull N postings per target role/region from Adzuna + USAJobs (respect rate limits, cache raw responses)
  → dedupe (hash of company+title+description prefix)
  → run each posting through the ParsedJob extraction + skill normalization  ← reuse!
  → store: job_postings(id, source, title, region, salary_min/max, posted_at)
           job_posting_skills(posting_id, skill_id, section_weight)
  → nightly aggregation into a materialized summary table:

CREATE TABLE skill_market_stats (
    skill_id      INT REFERENCES skills(id),
    region        TEXT,
    period        DATE,               -- month bucket
    posting_count INT,
    median_salary INT,                -- median of posting midpoints mentioning this skill
    p25_salary    INT, p75_salary INT,
    demand_rank   INT,
    PRIMARY KEY (skill_id, region, period)
);
```

Serve the UI and the roadmap-ranker from `skill_market_stats` only — never compute aggregates per request. Monthly period buckets give you trend lines ("demand for Rust up 18% over 6 months") once you've been ingesting for a while, which is a compelling reason to ship this feature early even if the UI comes later.

### Statistical honesty (this is the depth signal)

Naive "average salary for skill X" is misleading and a sharp interviewer will poke it. Handle, and document that you handled: **co-occurrence confounding** (postings mentioning Kubernetes are usually senior roles — Kubernetes doesn't *cause* the salary; at minimum bucket stats by seniority extracted from the posting, and say why); **missing-salary bias** (many postings omit salary; report the coverage rate); **medians over means** (salary is skewed); and **small-n suppression** (hide stats where posting_count < ~30). A short "limitations" note in the README about correlation vs. causation here is worth more than any chart.

- LLM cost control: extracting skills from thousands of postings via LLM adds up. Mitigations: cap ingestion volume, cache aggressively, and consider a cheap first-pass (your normalization cascade run directly over posting text with a keyword/alias scan) with LLM extraction reserved for the required/preferred section splitting. Batch APIs (both major vendors offer ~50% off async batches) fit this workload perfectly — knowing that is a nice practical detail.

### What to read

- Adzuna developer docs (developer.adzuna.com) and USAJobs API docs
- BLS OEWS homepage — how occupation wage data is structured
- Search terms: "materialized view Postgres", "Simpson's paradox" (the confounding issue above, by name), "Celery beat periodic tasks"

---

## 7. Tech Stack & Data Model (with auth, progress, and gamification in mind)

### The stack

- **Backend: FastAPI (Python).** Async, Pydantic-native (your extraction schemas double as API schemas — one source of truth), automatic OpenAPI docs. Use **SQLAlchemy 2.0 + Alembic** for ORM and migrations — recruiters notice migrations because they imply you treat the schema as evolving.
- **Database: PostgreSQL + pgvector.** One database for relational data *and* embeddings. Deliberately not adding a separate vector DB at this scale — put that sentence in the README.
- **Cache/queue: Redis**, backing **Celery** (or the lighter RQ) for background jobs: resume parsing, market ingestion, URL health checks. Anything slower than ~2s does not run in a request handler.
- **Frontend: Next.js + TypeScript + Tailwind.** Type the API responses (generate a TS client from FastAPI's OpenAPI spec — `openapi-typescript` — which is both less work and a professional touch).
- **Auth: don't roll your own.** Two sound options: (1) **Supabase** — hosted Postgres (pgvector supported) + auth + storage in one, fastest path, still lets you run FastAPI against it; (2) **Clerk or Auth0** in front of your own Postgres if you want infra separation. Either way your FastAPI verifies the provider's JWT on each request. Rolling custom password auth adds risk and zero portfolio value; the *decision* not to is the mature signal.
- **Deploy:** Docker Compose locally; Render/Railway/Fly for hosting; GitHub Actions running lint + tests + migrations on every PR. **Testing:** pytest, with the matching engine and Kahn's implementation as your best-covered modules — algorithmic code is where tests shine.

### Core data model (forward-compatible with gamification)

```
users(id, auth_provider_id, email, created_at)
resumes(id, user_id, file_url, parsed_json JSONB, parsed_at)
skills / skill_aliases / skill_edges / resources    ← Sections 2 & 5
user_skills(user_id, skill_id, evidence_score, source)   -- source: 'resume' | 'self_reported' | 'completed_roadmap'
jobs(id, user_id, source, parsed_json JSONB, captured_at)
gap_analyses(id, user_id, resume_id, job_id, overall_match, created_at)
gap_analysis_items(analysis_id, skill_id, gap_score, match_strength, explain JSONB)
roadmaps(id, user_id, analysis_id, created_at)
roadmap_items(id, roadmap_id, skill_id, level, resource_id, sort_order,
              status, completed_at)          -- status: todo | in_progress | done
-- gamification-ready, add later without migration pain:
user_events(id, user_id, event_type, entity_id, xp, created_at)  -- append-only event log
achievements(id, code, title, criteria JSONB)
user_achievements(user_id, achievement_id, earned_at)
```

The design insight for gamification: make `user_events` an **append-only event log** from day one (emit events for resume_uploaded, analysis_run, item_completed, streak_day even before any game UI exists). XP totals, streaks, levels, and achievements then become *derivations over the event stream*, so when you build gamification later you'll have historical data and zero schema surgery. Event-sourcing-lite like this is a genuinely good pattern to be able to discuss.

Since it's a learning platform, when you get to gamification, read up on **spaced repetition** (SM-2 algorithm — what Anki uses) and **streaks/XP design** (Duolingo's engineering blog has public posts) — spaced-repetition review of learned skills would fit Skill Delta's mission far better than points-for-clicks, and it's another real algorithm for the portfolio.

### Suggested build order

1. Postgres schema + skills taxonomy import (ESCO) + normalization cascade **with its eval set** — everything depends on this
2. Resume parsing pipeline (structured output + grounding) → store user_skills
3. Job parsing from pasted text (same pipeline, ParsedJob schema) — defer the extension until the backend endpoint is proven
4. Matching engine + explainability records **with its eval set**
5. Skill graph (curated core) + Kahn's + resource table + roadmap generation
6. Auth + progress tracking + the event log
7. Chrome extension (Tier 1 DOM text, then Tier 2 screenshot)
8. Market intelligence ingestion + stats
9. Gamification, multi-role analysis

### Master reading list (ordered)

1. Pydantic docs (models, JSON Schema) + Instructor docs — the extraction backbone
2. Anthropic tool-use/structured-output docs + Vision docs — API mechanics for text and image extraction
3. ESCO dataset exploration + rapidfuzz + sentence-transformers + pgvector README — normalization
4. Kahn's algorithm (CLRS or equivalent) + networkx toposort docs — paths
5. Chrome MV3 docs (captureVisibleTab, content scripts, messaging, storage) — extension
6. Adzuna + USAJobs API docs — market data
7. SQLAlchemy 2.0 + Alembic tutorials; FastAPI's own tutorial (genuinely excellent) — backbone
8. Supabase Auth (or Clerk) quickstart with FastAPI JWT verification — auth
9. "Simpson's paradox" + a Duolingo engineering blog post on streaks — the depth garnish

---

*One meta-note: keep a `DECISIONS.md` in the repo logging every tradeoff this guide flagged (why no scraping, why pgvector over Pinecone, why retrieval over generated links, why managed auth). Recruiters and interviewers read that file more carefully than code.*
