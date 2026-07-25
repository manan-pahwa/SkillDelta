"""Build eval/normalization_golden.csv from a hand-verified label map.

Why a builder (and not just a hand-typed CSV): every `match` row's `expected_canonical` must
be a string that actually exists as a skill in the production taxonomy — otherwise the label
is un-satisfiable and the eval is measuring nothing. This script validates each label against
the live DB and refuses to emit a row whose expected canonical isn't real, so mislabels are
caught at build time, not discovered as fake "failures" later.

The *mapping* (which raw string should map to which concept) is human judgment — that's the
hand-labeling the spec asks for. The canonical strings were confirmed by probing the taxonomy
(see the session log). Labels agree with observed behavior only where a human agrees the
behavior is correct; genuine gaps are labeled by ground truth and left to fail (e.g. CNN →
deep learning, which the cascade currently misses).

    python eval/build_golden.py            # regenerate the CSV (validates against the DB)

Rows are append-mostly after this: per the spec, never edit a row to make a failing eval pass.
"""

from __future__ import annotations

import csv
from pathlib import Path

from skilldelta_norm import config, db
from skilldelta_norm.text import clean

OUT = Path(__file__).parent / "normalization_golden.csv"

# --- exact / alias / case / spacing variants -> canonical (verified present in taxonomy) ---
# (raw, canonical, category)
VARIANTS: list[tuple[str, str, str]] = [
    # canonical-name and alias hits
    ("JavaScript", "JavaScript", "alias"), ("JS", "JavaScript", "abbreviation"),
    ("Javascript", "JavaScript", "case_variant"), ("java script", "JavaScript", "spacing_variant"),
    ("ECMAScript", "JavaScript", "alias"),
    ("TypeScript", "TypeScript", "alias"), ("ts", "TypeScript", "abbreviation"),
    ("React", "React", "alias"), ("react js", "React", "spacing_variant"),
    ("react.js", "React", "alias"), ("reactjs", "React", "alias"), ("REACT", "React", "case_variant"),
    ("Node.js", "Node.js", "alias"), ("nodejs", "Node.js", "alias"), ("node js", "Node.js", "spacing_variant"),
    ("Angular", "Angular", "alias"), ("Vue.js", "Vue.js", "alias"), ("vuejs", "Vue.js", "alias"),
    ("Python", "Python (computer programming)", "alias"), ("py", "Python (computer programming)", "abbreviation"),
    ("python", "Python (computer programming)", "case_variant"),
    ("Go", "Go", "alias"), ("golang", "Go", "alias"),
    ("Ruby", "Ruby (computer programming)", "alias"),
    ("Rust", "Rust", "alias"), ("Scala", "Scala", "alias"), ("Kotlin", "Kotlin", "alias"),
    ("Swift", "Swift (computer programming)", "alias"), ("PHP", "PHP", "alias"), ("Perl", "Perl", "alias"),
    ("C++", "C++", "alias"), ("cpp", "C++", "abbreviation"), ("C#", "C#", "alias"), ("csharp", "C#", "abbreviation"),
    (".NET", ".NET", "alias"), ("dotnet", ".NET", "abbreviation"), ("MATLAB", "MATLAB", "alias"),
    ("SQL", "SQL", "alias"), ("PostgreSQL", "PostgreSQL", "alias"), ("postgres", "PostgreSQL", "alias"),
    ("psql", "PostgreSQL", "abbreviation"), ("MySQL", "MySQL", "alias"), ("MongoDB", "MongoDB", "alias"),
    ("Redis", "Redis", "alias"),
    ("scikit-learn", "scikit-learn", "alias"), ("sklearn", "scikit-learn", "abbreviation"),
    ("scikit learn", "scikit-learn", "spacing_variant"),
    ("scikitlearn", "scikit-learn", "spacing_variant"),   # merged from labeled_sample.csv (D25)
    ("pandas", "pandas", "alias"), ("numpy", "NumPy", "case_variant"), ("NumPy", "NumPy", "alias"),
    ("PyTorch", "PyTorch", "alias"), ("pytorch", "PyTorch", "case_variant"), ("torch", "PyTorch", "alias"),
    ("TensorFlow", "TensorFlow", "alias"), ("tensorflow", "TensorFlow", "case_variant"),
    ("tensor flow", "TensorFlow", "spacing_variant"),
    ("machine learning", "machine learning", "alias"), ("ML", "machine learning", "abbreviation"),
    ("deep learning", "deep learning", "alias"),
    ("NLP", "natural language processing", "abbreviation"),
    ("natural language processing", "natural language processing", "alias"),
    ("computer vision", "computer vision", "alias"),
    ("Docker", "Docker", "alias"), ("docker", "Docker", "case_variant"),
    ("Kubernetes", "Kubernetes", "alias"), ("k8s", "Kubernetes", "abbreviation"), ("kubernetes", "Kubernetes", "case_variant"),
    ("Git", "Git", "alias"), ("Jenkins", "Jenkins", "alias"), ("Terraform", "Terraform", "alias"),
    ("Ansible", "Ansible", "alias"),
    ("HTML", "HTML", "alias"), ("html5", "HTML", "alias"), ("CSS", "CSS", "alias"), ("css3", "CSS", "alias"),
    ("Sass", "Sass", "alias"), ("Bootstrap", "Bootstrap", "alias"),
    ("Django", "Django", "alias"), ("Flask", "Flask", "alias"), ("FastAPI", "FastAPI", "alias"),
    ("Spring Boot", "Spring Boot", "alias"), ("spring", "Spring Boot", "alias"),
    ("REST API", "REST API", "alias"), ("rest", "REST API", "abbreviation"), ("GraphQL", "GraphQL", "alias"),
    ("Bash", "Bash", "alias"),
    ("AWS", "Amazon Web Services", "abbreviation"), ("aws", "Amazon Web Services", "abbreviation"),
    ("GCP", "Google Cloud Platform", "abbreviation"), ("Azure", "Microsoft Azure", "alias"),
    ("Apache Spark", "Apache Spark", "alias"), ("spark", "Apache Spark", "alias"),
    ("Apache Kafka", "Apache Kafka", "alias"), ("kafka", "Apache Kafka", "alias"), ("Hadoop", "Hadoop", "alias"),
    ("project management", "project management", "alias"),
    # exact-hit concept phrases (an alias or ESCO preferred label — resolve via Tier 1)
    ("cloud computing", "cloud technologies", "abbreviation"),
    ("continuous integration", "CI/CD", "abbreviation"), ("ci/cd", "CI/CD", "abbreviation"),
    # extra case / spacing variants across diverse concepts (all correct labels)
    ("type script", "TypeScript", "spacing_variant"), ("Java Script", "JavaScript", "spacing_variant"),
    ("graph ql", "GraphQL", "spacing_variant"), ("Postgres SQL", "PostgreSQL", "spacing_variant"),
    ("node.JS", "Node.js", "case_variant"), ("GOLANG", "Go", "case_variant"),
    ("DOCKER", "Docker", "case_variant"), ("KUBERNETES", "Kubernetes", "case_variant"),
    ("mongodb", "MongoDB", "case_variant"), ("DJANGO", "Django", "case_variant"),
    ("git", "Git", "case_variant"), ("BASH", "Bash", "case_variant"),
]

# --- typos (fuzzy tier); scores calibrated so labels sit on the right side of the threshold ---
TYPOS: list[tuple[str, str]] = [
    ("javascrpt", "JavaScript"), ("javascrit", "JavaScript"),
    ("kubernets", "Kubernetes"), ("kuberntes", "Kubernetes"), ("kubernetes cluster", "Kubernetes"),
    ("typescrpt", "TypeScript"), ("postgresql", "PostgreSQL"), ("tensorflwo", "TensorFlow"),
    ("panda", "pandas"), ("djnago", "Django"),
    # calibrated to pass the >=92 fuzzy gate
    ("mongdb", "MongoDB"), ("tensorlow", "TensorFlow"), ("dockerr", "Docker"),
    ("pythonn", "Python (computer programming)"), ("angularr", "Angular"),
    ("jenkis", "Jenkins"), ("graphqel", "GraphQL"), ("scikit-lern", "scikit-learn"),
    # just below the gate (90.0) -> honest recall gaps the eval should show
    ("kubernetis", "Kubernetes"), ("javascritp", "JavaScript"),
]

# --- semantic / conceptual variants (embedding tier). Targets a human agrees with. --------
# (raw, canonical, outcome, note)
SEMANTIC: list[tuple[str, str, str, str]] = [
    ("container orchestration", "Kubernetes", "match", "embedding"),
    ("deep neural networks", "deep learning", "match", "embedding"),
    ("natural language understanding", "natural language processing", "match", "embedding"),
    ("Photoshop", "Adobe Photoshop", "match", "brand_variant via embedding"),
    ("Excel", "use spreadsheets software", "match", "brand->ESCO competence, embedding 0.557"),
    ("MS Excel", "use spreadsheets software", "match", "brand->ESCO competence"),
    ("dockr", "Docker", "match", "below fuzzy(90.9); resolves via embedding"),
    ("neural networks", "artificial neural networks", "match", "embedding"),
    ("web development", "web programming", "match", "embedding"),
    ("distributed systems", "distributed computing", "match", "embedding"),
    ("unit testing", "perform software unit testing", "match", "embedding->ESCO competence"),
    ("object oriented programming", "object-oriented modelling", "match", "embedding"),
    # Genuine gaps — ground-truth label, cascade currently MISSES (kept per spec, not gamed):
    ("convolutional neural networks", "deep learning", "match", "GAP: currently unresolved"),
]

# --- dangerous short / near-pairs -------------------------------------------------------
# (raw, canonical, outcome, category, note)
DANGEROUS: list[tuple[str, str, str, str, str]] = [
    ("Java", "Java (computer programming)", "match", "dangerous_short", "must NOT be JavaScript"),
    ("R", "R", "match", "dangerous_short", "lone letter"),
    ("Go", "Go", "match", "dangerous_short", ""),
    ("C++", "C++", "match", "dangerous_short", "must NOT be C or C#"),
    ("C#", "C#", "match", "dangerous_short", "must NOT be C or C++"),
    ("Ruby", "Ruby (computer programming)", "match", "dangerous_short", ""),
    ("Rust", "Rust", "match", "dangerous_short", "must NOT be R"),
    ("SQL", "SQL", "match", "dangerous_short", "must NOT be MySQL"),
    ("MySQL", "MySQL", "match", "dangerous_short", "must NOT be SQL"),
    ("C", "", "no_match", "dangerous_short", "C-language absent from ESCO; must not map to C++/C#"),
]

# --- adversarial exact/fuzzy-edge rows (T2) -------------------------------------------------
# Real résumé-text artifacts that stress the cleaner where a hand-authored set doesn't. Each
# resolves via the Tier-1b base_form fallback (parenthetical / version / header stripped) or,
# for '/'-compounds, tests the D23 policy. (raw, canonical_or_"", outcome, category)
ADVERSARIAL: list[tuple[str, str, str, str]] = [
    # Parenthetical qualifiers — base_form strips the trailing "(...)"; base resolves exactly.
    ("Python (advanced)", "Python (computer programming)", "match", "parenthetical"),
    ("SQL (intermediate)", "SQL", "match", "parenthetical"),
    ("React (hooks)", "React", "match", "parenthetical"),
    ("Java (backend)", "Java (computer programming)", "match", "parenthetical"),
    # Version-numbered — a trailing version is metadata, not a different skill; base_form strips it.
    ("Python 3.11", "Python (computer programming)", "match", "versioned"),
    ("React 18", "React", "match", "versioned"),
    ("Node.js 20", "Node.js", "match", "versioned"),
    ("Java 17", "Java (computer programming)", "match", "versioned"),
    # Header contamination — a section label glued to the first skill; base_form strips "X: ".
    ("Technical Skills: Python", "Python (computer programming)", "match", "header"),
    ("Languages: Java", "Java (computer programming)", "match", "header"),
    ("Frameworks: React", "React", "match", "header"),
    # Slashed / concatenated compounds — D23 policy: a compound naming >1 skill resolves only if
    # it is itself an exact alias (CI/CD), else it is unresolved (splitting is the extraction
    # layer's job — normalization must NOT collapse "HTML/CSS" to one arbitrary half).
    ("CI/CD", "CI/CD", "match", "compound"),                        # single named concept -> exact
    ("HTML/CSS", "", "no_match", "compound"),                       # two skills -> extraction's job
    ("JavaScript/TypeScript", "", "no_match", "compound"),
    ("JavaScript/TypeScript/Node", "", "no_match", "compound"),     # 3+ items, same policy
    ("AWS/GCP/Azure", "", "no_match", "compound"),
    ("TCP/IP", "", "no_match", "compound"),                         # compound-shaped, no exact entry
    # Casing beyond simple folding — casefold must preserve meaningful patterns, not destroy them.
    ("iOS", "iOS", "match", "casing"),
]

# --- taxonomy gaps: real tools ESCO doesn't cover (should resolve, but our vocab lacks them).
# Correct iff normalize() returns None; a false-match to something else is the failure. These
# are reported separately (T3) and are the signal for when the tech supplement needs growing.
# Verified absent from the taxonomy by build-time validation (no exact/alias hit).
TAXONOMY_GAP: list[str] = [
    "Bun", "htmx", "Astro", "Deno", "SvelteKit", "tRPC", "Polars", "DuckDB",
    "LangChain", "Zustand",
]

# --- true negatives (nonsense + non-skill phrases) --------------------------------------
NEGATIVES: list[str] = [
    "flurbotron", "asdfqwer zzz", "qwlkkj supercalifragil", "totally made up frameworkzz",
    "team player", "5 years of experience", "self-starter", "hard worker", "detail oriented",
    "fast learner", "results driven", "go-getter", "wearing many hats",
    "responsible for", "cross functional teams", "various technologies", "strong work ethic",
    "willing to learn", "proficient user", "and much more", "day to day tasks",
    "asdfqwer zzz nonsense",   # merged from labeled_sample.csv (D25)
]


def _split(i: int) -> str:
    """Deterministic ~20% test split (every 5th row within its ordered section)."""
    return "test" if i % 5 == 4 else "dev"


def build() -> list[dict]:
    rows: list[dict] = []
    for raw, canon, cat in VARIANTS:
        rows.append(dict(raw_string=raw, expected_canonical=canon, expected_outcome="match",
                         category=cat, notes=""))
    for raw, canon in TYPOS:
        rows.append(dict(raw_string=raw, expected_canonical=canon, expected_outcome="match",
                         category="typo", notes=""))
    for raw, canon, outcome, note in SEMANTIC:
        rows.append(dict(raw_string=raw, expected_canonical=canon, expected_outcome=outcome,
                         category="semantic", notes=note))
    for raw, canon, outcome, cat, note in DANGEROUS:
        rows.append(dict(raw_string=raw, expected_canonical=canon, expected_outcome=outcome,
                         category=cat, notes=note))
    for raw, canon, outcome, cat in ADVERSARIAL:
        rows.append(dict(raw_string=raw, expected_canonical=canon, expected_outcome=outcome,
                         category=cat, notes="adversarial edge (T2)"))
    for raw in TAXONOMY_GAP:
        rows.append(dict(raw_string=raw, expected_canonical="", expected_outcome="taxonomy_gap",
                         category="taxonomy_gap", notes="real tool absent from ESCO"))
    for raw in NEGATIVES:
        rows.append(dict(raw_string=raw, expected_canonical="", expected_outcome="no_match",
                         category="negative", notes=""))
    for i, r in enumerate(rows):
        r["split"] = _split(i)
    return rows


def validate(rows: list[dict], conn) -> None:
    """Two invariants, so no row is un-satisfiable (D18) and no gap is mislabeled (T3):
    - every `match` row's expected canonical must exist as a skill (casefolded);
    - every `taxonomy_gap` row must be genuinely absent — no exact canonical/alias hit.
    """
    have = {clean(r["canonical_name"]) for r in conn.execute("SELECT canonical_name FROM skills")}
    bad = [r for r in rows if r["expected_outcome"] == "match" and clean(r["expected_canonical"]) not in have]
    for r in bad:
        print(f"  !! label points at non-existent canonical: {r['raw_string']!r} -> "
              f"{r['expected_canonical']!r}")

    not_gaps = []
    for r in rows:
        if r["expected_outcome"] != "taxonomy_gap":
            continue
        raw = r["raw_string"]
        if db.find_skill_id_by_alias(conn, raw) is not None or \
                db.find_skill_id_by_clean_name(conn, raw) is not None:
            not_gaps.append(raw)
            print(f"  !! taxonomy_gap row is actually present in the taxonomy: {raw!r}")

    if bad or not_gaps:
        raise SystemExit(f"{len(bad)} invalid labels + {len(not_gaps)} false gaps; fix the map first")


def main() -> None:
    conn = db.connect(config.DB_PATH)
    rows = build()
    validate(rows, conn)
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["raw_string", "expected_canonical", "expected_outcome",
                                          "category", "notes", "split"])
        w.writeheader()
        w.writerows(rows)
    cats: dict[str, int] = {}
    for r in rows:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    n = len(rows)
    print(f"[golden] wrote {n} rows -> {OUT}")
    print("[golden] category mix:")
    for cat, k in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"    {cat:16} {k:3}  ({k / n:4.0%})")
    dev = sum(1 for r in rows if r["split"] == "dev")
    print(f"[golden] split: dev={dev}  test={n - dev}")


if __name__ == "__main__":
    main()
