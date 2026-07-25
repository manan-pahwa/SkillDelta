"""Configuration for the normalization cascade.

Everything is overridable by environment variable so the same code runs against a
local SQLite file in dev and (later) a Postgres+pgvector URL in prod without edits.
"""

from __future__ import annotations

import os
from pathlib import Path

# .../normalization/src/skilldelta_norm/config.py -> parents[1] == .../normalization
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ESCO_DIR = DATA_DIR / "esco"


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


# --- Storage ---
DB_PATH = Path(_env("SKILLDELTA_DB_PATH", str(DATA_DIR / "skill_delta.db")))

# --- Tier 2 (fuzzy) / Tier 3 (embedding) thresholds ---
# rapidfuzz token_sort_ratio is 0..100; cosine is 0..1. Guide §2 recommends
# fuzzy >= 92 and embedding ~0.75-0.85. Tune these against eval/ (see README).
FUZZY_THRESHOLD = float(_env("SKILLDELTA_FUZZY_THRESHOLD", "92"))
# 0.55 chosen from measured data: all-mpnet true semantic matches cluster at 0.58-0.65
# while gibberish tops out ~0.35, a wide safe gap. See DECISIONS.md D10.
EMBED_THRESHOLD = float(_env("SKILLDELTA_EMBED_THRESHOLD", "0.55"))

# --- Tier 3 embedding model ---
# Guide §2 default is all-mpnet-base-v2 (768-dim). Swap to all-MiniLM-L6-v2 for a
# smaller/faster model, or a BGE/E5 model for higher MTEB scores, with no code change.
EMBED_MODEL = _env("SKILLDELTA_EMBED_MODEL", "sentence-transformers/all-mpnet-base-v2")

# --- ESCO source (tabiya-tech mirror of ESCO v1.1.1; see DECISIONS.md D2) ---
ESCO_SKILLS_URL = _env(
    "SKILLDELTA_ESCO_URL",
    "https://raw.githubusercontent.com/tabiya-tech/tabiya-open-dataset"
    "/main/tabiya-esco-v1.1.1/csv/skills.csv",
)
ESCO_SKILLS_CSV = ESCO_DIR / "skills.csv"

# Attribution required by ESCO's licence (Commission Decision 2011/833/EU).
ESCO_ATTRIBUTION = "This service uses the ESCO classification of the European Commission."
