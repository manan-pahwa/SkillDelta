"""(Re)build the Tier-3 canonical-skill embeddings without re-importing the vocabulary.

    python scripts/build_embeddings.py                 # all skills
    python scripts/build_embeddings.py --missing-only   # only skills lacking a vector
    python scripts/build_embeddings.py --limit 50       # quick smoke test

`--missing-only` is the cheap back-fill for skills the review loop added via `new` without
`--embed`: it embeds just those rows so they become targets of the semantic tier.
"""

from __future__ import annotations

import argparse

from skilldelta_norm import config, db
from skilldelta_norm.indexing import build_embeddings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--missing-only", action="store_true",
                    help="embed only skills with no vector yet (back-fill)")
    args = ap.parse_args()

    conn = db.connect(config.DB_PATH)
    print(f"[embed] model = {config.EMBED_MODEL}")
    n = build_embeddings(conn, batch_size=args.batch_size, limit=args.limit,
                         missing_only=args.missing_only)
    print(f"[embed] embedded {n} skills -> {config.DB_PATH}")
    print("[done]", db.counts(conn))


if __name__ == "__main__":
    main()
