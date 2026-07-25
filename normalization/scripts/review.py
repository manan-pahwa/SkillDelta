"""CLI for the unresolved-skills review loop (guide §2, tier 4).

The cascade files everything it can't resolve into the review queue; this tool is how a
human drains it — promoting a string to an alias of an existing skill, to a brand-new
skill, or marking it junk. Every action is an audit-trail stamp on the queue row.

    # from normalization/, inside the venv
    python scripts/review.py stats
    python scripts/review.py list                     # pending queue, most-frequent first
    python scripts/review.py list --status resolved
    python scripts/review.py search kuber             # find a target skill id to attach to
    python scripts/review.py alias <cleaned> <skill_id>
    python scripts/review.py new   <cleaned> "<Canonical Name>" [--category tech] [--embed]
    python scripts/review.py reject <cleaned>

`new --embed` gives the created skill a Tier-3 vector (loads the embedding model); omit it
to attach exact-only now and back-fill with scripts/build_embeddings.py later.
"""

from __future__ import annotations

import argparse

from skilldelta_norm import config, db, review


def _fmt(row) -> str:
    miss = f"{row['best_method']}={row['best_score']:.2f}" if row["best_method"] else "no near-miss"
    extra = ""
    if row["status"] != "pending":
        extra = f"  -> {row['resolution']} (skill_id={row['resolved_skill_id']})"
    return f"  {row['cleaned']:32} x{row['count']:<4} [{miss}]{extra}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Review and resolve the unresolved-skills queue.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="show queue entries")
    p.add_argument("--status", default="pending", choices=["pending", "resolved", "rejected"])
    p.add_argument("--limit", type=int, default=50)

    sub.add_parser("stats", help="counts by status")

    p = sub.add_parser("search", help="find a skill id by name/alias substring (for 'alias')")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=15)

    p = sub.add_parser("alias", help="attach a queued string to an existing skill")
    p.add_argument("cleaned")
    p.add_argument("skill_id", type=int)

    p = sub.add_parser("new", help="create a new skill from a queued string")
    p.add_argument("cleaned")
    p.add_argument("canonical_name")
    p.add_argument("--category", default="tech")
    p.add_argument("--embed", action="store_true", help="also compute a Tier-3 embedding")

    p = sub.add_parser("reject", help="mark a queued string as junk")
    p.add_argument("cleaned")

    args = ap.parse_args()
    conn = db.connect(config.DB_PATH)
    db.migrate(conn)

    if args.cmd == "stats":
        print(review.stats(conn))
        return

    if args.cmd == "list":
        rows = db.list_unresolved(conn, status=args.status, limit=args.limit)
        print(f"\n{args.status} queue ({len(rows)} shown):")
        print("\n".join(_fmt(r) for r in rows) or "  (empty)")
        print()
        return

    if args.cmd == "search":
        like = f"%{args.query.strip()}%"
        rows = conn.execute(
            "SELECT DISTINCT s.id, s.canonical_name, s.category FROM skills s "
            "LEFT JOIN skill_aliases a ON a.skill_id = s.id "
            "WHERE s.canonical_name LIKE ? OR a.alias LIKE ? "
            "ORDER BY s.id LIMIT ?",
            (like, like, args.limit),
        ).fetchall()
        for r in rows:
            print(f"  {r['id']:>6}  {r['canonical_name']:40} {r['category'] or ''}")
        if not rows:
            print("  (no matches)")
        return

    try:
        if args.cmd == "alias":
            print(review.resolve_as_alias(conn, args.cleaned, args.skill_id))
        elif args.cmd == "new":
            embedder = None
            if args.embed:
                from skilldelta_norm.embeddings import get_embedder

                embedder = get_embedder()
            print(review.resolve_as_new_skill(
                conn, args.cleaned, args.canonical_name,
                category=args.category, embedder=embedder,
            ))
        elif args.cmd == "reject":
            print(review.reject(conn, args.cleaned))
    except review.ReviewError as exc:
        raise SystemExit(f"error: {exc}")


if __name__ == "__main__":
    main()
