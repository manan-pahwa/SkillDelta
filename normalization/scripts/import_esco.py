"""Seed the skill vocabulary: download ESCO, import it, layer the tech supplement,
then (optionally) build embeddings.

Usage (from the `normalization/` dir, inside the venv):

    python scripts/import_esco.py --reset               # full build incl. embeddings
    python scripts/import_esco.py --reset --no-embeddings
    python scripts/import_esco.py --reset --limit 500   # quick subset for testing
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import requests

from skilldelta_norm import config, db
from skilldelta_norm.indexing import build_embeddings

# ESCO DESCRIPTION/ALTLABELS cells can be large; lift the CSV field cap.
csv.field_size_limit(10_000_000)


def download(url: str, dest: Path, *, force: bool = False) -> None:
    if dest.exists() and not force:
        print(f"[esco] using cached {dest.name} ({dest.stat().st_size // 1024} KB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[esco] downloading {url}")
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                f.write(chunk)
    print(f"[esco] saved {dest.name} ({dest.stat().st_size // 1024} KB)")


def import_esco(conn, csv_path: Path, *, limit: int | None = None) -> int:
    n = 0
    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"PREFERREDLABEL", "ALTLABELS", "ORIGINURI", "SKILLTYPE", "DESCRIPTION"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"[esco] CSV missing expected columns: {sorted(missing)}")
        for row in reader:
            name = (row.get("PREFERREDLABEL") or "").strip()
            if not name:
                continue
            sid = db.insert_skill(
                conn,
                name,
                category=(row.get("SKILLTYPE") or None),
                reuse_level=(row.get("REUSELEVEL") or None),
                esco_uri=(row.get("ORIGINURI") or None),
                description=(row.get("DESCRIPTION") or None),
                source="esco",
            )
            for alias in (row.get("ALTLABELS") or "").split("\n"):
                alias = alias.strip()
                if alias:
                    db.add_alias(conn, sid, alias, source="esco")
            n += 1
            if n % 2000 == 0:
                conn.commit()
                print(f"[esco] {n} skills...")
            if limit and n >= limit:
                break
    conn.commit()
    return n


def import_supplement(conn, path: Path) -> tuple[int, int]:
    """Attach curated tech aliases to an existing ESCO skill when one matches; else
    create a new skill. Avoids duplicate canonical rows (see DECISIONS.md D3)."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    created = attached = 0
    for e in entries:
        canonical = e["canonical"]
        sid = db.find_skill_id_for_canonical(conn, canonical)
        if sid is None:
            sid = db.insert_skill(conn, canonical, category=e.get("category", "tech"),
                                  source="tech_supplement")
            created += 1
        else:
            attached += 1
        db.add_alias(conn, sid, canonical, source="tech_supplement")
        for alias in e.get("aliases", []):
            db.add_alias(conn, sid, alias, source="tech_supplement")
    conn.commit()
    return created, attached


def main() -> None:
    ap = argparse.ArgumentParser(description="Seed the Skill Delta normalization vocabulary.")
    ap.add_argument("--reset", action="store_true", help="drop and recreate all tables first")
    ap.add_argument("--no-embeddings", action="store_true", help="skip Tier-3 embedding build")
    ap.add_argument("--force-download", action="store_true", help="re-download the ESCO CSV")
    ap.add_argument("--limit", type=int, default=None, help="import only the first N ESCO skills")
    ap.add_argument("--supplement", default=str(Path(__file__).parent / "tech_supplement.json"))
    args = ap.parse_args()

    download(config.ESCO_SKILLS_URL, config.ESCO_SKILLS_CSV, force=args.force_download)

    conn = db.connect(config.DB_PATH)
    if args.reset:
        conn.executescript(
            "DROP TABLE IF EXISTS skill_aliases;"
            "DROP TABLE IF EXISTS unresolved_skills;"
            "DROP TABLE IF EXISTS skills;"
        )
        conn.commit()
    db.init_schema(conn)

    existing = db.counts(conn)["skills"]
    if existing and not args.reset:
        print(f"[warn] {existing} skills already present; pass --reset for a clean rebuild.",
              file=sys.stderr)

    n = import_esco(conn, config.ESCO_SKILLS_CSV, limit=args.limit)
    print(f"[esco] imported {n} skills")
    created, attached = import_supplement(conn, Path(args.supplement))
    print(f"[supplement] created {created} new, attached to {attached} existing")

    if not args.no_embeddings:
        print("[embed] building embeddings (downloads the model on first run)...")
        m = build_embeddings(conn)
        print(f"[embed] embedded {m} skills")

    print("[done]", db.counts(conn))
    print(config.ESCO_ATTRIBUTION)


if __name__ == "__main__":
    main()
