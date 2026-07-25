"""Backfill skills.reuse_level from the ESCO CSV for a DB imported before the column existed.

Maps each skill to its ESCO REUSELEVEL (transversal | cross-sector | sector-specific |
occupation-specific) by joining on the ESCO URI. Drives the transversal embedding-index
filter (DECISIONS.md D21). Idempotent — safe to re-run.

    python scripts/backfill_reuse_level.py
"""

from __future__ import annotations

import csv

from skilldelta_norm import config, db

csv.field_size_limit(10_000_000)


def main() -> None:
    conn = db.connect(config.DB_PATH)
    db.migrate(conn)  # ensure the reuse_level column exists

    uri_to_level: dict[str, str] = {}
    with open(config.ESCO_SKILLS_CSV, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            uri = (row.get("ORIGINURI") or "").strip()
            lvl = (row.get("REUSELEVEL") or "").strip()
            if uri and lvl:
                uri_to_level[uri] = lvl

    updated = 0
    for uri, lvl in uri_to_level.items():
        cur = conn.execute(
            "UPDATE skills SET reuse_level = ? WHERE esco_uri = ? AND reuse_level IS NULL",
            (lvl, uri),
        )
        updated += cur.rowcount
    conn.commit()

    dist = conn.execute(
        "SELECT reuse_level, COUNT(*) n FROM skills GROUP BY reuse_level ORDER BY n DESC"
    ).fetchall()
    print(f"[backfill] set reuse_level on {updated} skills")
    for r in dist:
        print(f"    {str(r['reuse_level']):22} {r['n']}")


if __name__ == "__main__":
    main()
