"""Golden-set eval runner — Part 2 of .docs/normalization-tests-and-evals.md.

Unlike the unit tests (fixture taxonomy, fake embedder), this runs `normalize()` over the
**full production taxonomy** against a hand-labeled golden CSV and reports accuracy metrics,
a per-tier / per-category breakdown, and every failure. It also writes a JSON artifact so
trends are diffable across commits, and supports a threshold `--sweep`.

    python eval/run_normalization_eval.py                 # report on the whole set
    python eval/run_normalization_eval.py --split test    # report on the held-out split
    python eval/run_normalization_eval.py --sweep         # tune fuzzy/embed thresholds
    python eval/run_normalization_eval.py --enqueue       # also populate unresolved_skills

Design: the tier signals (exact hit / best fuzzy score / best embedding cosine) are computed
**once per row**; the cascade decision for any (fuzzy_thr, embed_thr) is then a pure function
of those signals, so `--sweep` needs no re-encoding. `decide()` mirrors cascade.py exactly
(same denylist guards on both tiers); a self-check asserts it matches the real normalizer at
the configured thresholds so the two can't drift.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

from skilldelta_norm import config, db
from skilldelta_norm.cascade import SkillNormalizer
from skilldelta_norm.denylist import is_denied
from skilldelta_norm.store import SkillIndex
from skilldelta_norm.text import base_form, clean, is_compound, keys

HERE = Path(__file__).parent
GOLDEN = HERE / "normalization_golden.csv"
RESULTS = HERE / "results"


# --- per-row tier signals, computed once -------------------------------------------------

class Signal:
    __slots__ = ("row", "clean_key", "exact", "base_exact", "fuzzy", "embed")

    def __init__(self, row, clean_key, exact, base_exact, fuzzy, embed):
        self.row = row              # the golden CSV row (dict)
        self.clean_key = clean_key
        self.exact = exact          # Tier 1 (skill_id, matched_text) | None
        self.base_exact = base_exact  # Tier 1b base_form fallback hit | None
        self.fuzzy = fuzzy          # (skill_id, score, alias_text) | None
        self.embed = embed          # (skill_id, cosine) | None


def compute_signals(rows, index: SkillIndex, embedder) -> list[Signal]:
    sigs: list[Signal] = []
    misses = []                     # rows needing an embedding vector (exact+fuzzy missed order irrelevant)
    for row in rows:
        raw = row["raw_string"]
        ck, sk = keys(raw)
        exact = index.exact_lookup(ck, sk) if ck else None
        # Tier 1b: exact on the qualifier-stripped base form ("Python (advanced)" -> python).
        base_exact = None
        if ck and exact is None:
            bk, bs = keys(base_form(raw))
            if bk and bk != ck:
                base_exact = index.exact_lookup(bk, bs)
        fuzzy = index.fuzzy_best(ck) if ck else None
        sig = Signal(row, ck, exact, base_exact, fuzzy, None)
        sigs.append(sig)
        # Embedding is consulted only when exact + base_form both missed and it isn't a compound
        # (which the cascade refuses before Tier 3) — mirror that so the signal set matches.
        if ck and exact is None and base_exact is None and not is_compound(ck):
            misses.append(sig)

    if embedder is not None and index.has_embeddings and misses:
        vecs = embedder.encode([s.clean_key for s in misses])
        for s, v in zip(misses, vecs):
            s.embed = index.embedding_best(v)
    return sigs


def decide(sig: Signal, index: SkillIndex, fuzzy_thr: float, embed_thr: float):
    """Reproduce the cascade's tier choice from precomputed signals. Mirrors cascade.py."""
    if not sig.clean_key:
        return None, "none"
    if sig.exact:
        return sig.exact[0], "exact"
    if sig.base_exact:                      # Tier 1b — base_form exact fallback
        return sig.base_exact[0], "exact"
    if is_compound(sig.clean_key):          # compound guard — no fuzzy/embedding collapse
        return None, "none"
    fz = sig.fuzzy
    if fz and fz[1] >= fuzzy_thr and not is_denied(sig.clean_key, clean(fz[2])):
        return fz[0], "fuzzy"
    em = sig.embed
    if em and em[1] >= embed_thr:
        name = index.meta[em[0]].canonical_name
        if not is_denied(sig.clean_key, clean(name)):
            return em[0], "embedding"
    return None, "none"


# --- scoring -----------------------------------------------------------------------------

def score(sigs, index, fuzzy_thr, embed_thr):
    tp = wrong = missed = false_accept = tn = 0
    tg_correct = tg_total = 0                    # taxonomy_gap rows, reported separately (T3)
    main_n = 0                                   # rows counted in the main accuracy denominator
    per_tier = defaultdict(lambda: {"n": 0, "correct": 0})
    per_cat = defaultdict(lambda: {"n": 0, "correct": 0})
    failures = []

    for s in sigs:
        row = s.row
        expected = clean(row["expected_canonical"])
        outcome = row["expected_outcome"]
        should_match = outcome == "match"
        cat = row.get("category") or "?"
        per_cat[cat]["n"] += 1

        skill_id, tier = decide(s, index, fuzzy_thr, embed_thr)
        got_name = index.meta[skill_id].canonical_name if skill_id is not None else None
        got = clean(got_name) if got_name else None

        # taxonomy_gap: a skill that SHOULD exist but doesn't — correct iff it goes to None
        # (unresolved), a false-match if the embedding tier reaches for something. Kept out of
        # the match/no_match precision/recall so a coverage gap can't flatter or tank them.
        if outcome == "taxonomy_gap":
            tg_total += 1
            if skill_id is None:
                tg_correct += 1
                per_cat[cat]["correct"] += 1
            else:
                failures.append((row["raw_string"], "(taxonomy gap; want None)", got_name, tier, cat))
            continue

        main_n += 1
        if skill_id is None:
            if should_match:
                missed += 1
                failures.append((row["raw_string"], row["expected_canonical"], "None", "none", cat))
            else:
                tn += 1
                per_cat[cat]["correct"] += 1
            continue

        per_tier[tier]["n"] += 1
        if should_match and got == expected:
            tp += 1
            per_tier[tier]["correct"] += 1
            per_cat[cat]["correct"] += 1
        elif not should_match:
            false_accept += 1
            failures.append((row["raw_string"], "(should be no_match)", got_name, tier, cat))
        else:
            wrong += 1
            failures.append((row["raw_string"], row["expected_canonical"], got_name, tier, cat))

    matched = tp + wrong + false_accept
    should = sum(1 for s in sigs if s.row["expected_outcome"] == "match")
    negatives = main_n - should
    precision = tp / matched if matched else 0.0
    recall = tp / should if should else 0.0
    accuracy = (tp + tn) / main_n if main_n else 0.0
    return {
        "n": main_n, "tp": tp, "wrong": wrong, "missed": missed,
        "false_accept": false_accept, "tn": tn, "negatives": negatives,
        "precision": precision, "recall": recall, "accuracy": accuracy,
        "taxonomy_gap_correct": tg_correct, "taxonomy_gap_total": tg_total,
        "per_tier": dict(per_tier), "per_cat": dict(per_cat), "failures": failures,
    }


# --- reporting ---------------------------------------------------------------------------

def print_report(m, fuzzy_thr, embed_thr, taxonomy_n):
    print(f"\n== Normalization Eval — {date.today()} — taxonomy {taxonomy_n} skills ==")
    print(f"   thresholds: fuzzy>={fuzzy_thr:g}  embed>={embed_thr:g}")
    print(f"overall:       accuracy {m['accuracy']:.3f}   ({m['tp'] + m['tn']}/{m['n']} correct)")
    print(f"match rows:    precision {m['precision']:.3f}  recall {m['recall']:.3f}")
    correct_neg = m["tn"]
    print(f"no-match rows: correctly rejected {correct_neg}/{m['negatives']} "
          f"({m['false_accept']} false accepts)")
    if m["taxonomy_gap_total"]:
        tg = m["taxonomy_gap_total"]
        print(f"taxonomy gaps: correctly unresolved {m['taxonomy_gap_correct']}/{tg} "
              f"(missing-skill rows, reported separately; grow the tech supplement if this climbs)")
    print("\nper-tier contribution:")
    for tier in ("exact", "fuzzy", "embedding"):
        d = m["per_tier"].get(tier, {"n": 0, "correct": 0})
        share = d["n"] / (m["tp"] + m["wrong"] + m["false_accept"]) if (m["tp"] + m["wrong"] + m["false_accept"]) else 0
        acc = d["correct"] / d["n"] if d["n"] else 0.0
        print(f"  {tier:10} {share:5.1%} of matches   accuracy {acc:.3f}  (n={d['n']})")
    print("\nper-category accuracy:")
    for cat in sorted(m["per_cat"]):
        d = m["per_cat"][cat]
        print(f"  {cat:16} {d['correct'] / d['n']:.2f}  (n={d['n']})")
    if m["failures"]:
        print(f"\nfailures ({len(m['failures'])}, all listed):")
        for raw, exp, got, tier, cat in m["failures"]:
            print(f"  raw={raw!r:34} got={str(got)!r:34} expected={exp!r:30} tier={tier} [{cat}]")
    print()


def load_rows(path: Path, split: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if split != "all":
        rows = [r for r in rows if (r.get("split") or "test") == split]
    return rows


def sweep(sigs, index):
    # The spec suggests fuzzy 85..97 and embed 0.65..0.90; the embed grid is widened DOWN to
    # 0.55 to include the production default (DECISIONS.md D10), which sits below the spec's
    # range — otherwise the sweep can't see the operating point actually in use.
    fuzzy_grid = list(range(85, 98))
    embed_grid = [round(0.55 + 0.025 * i, 3) for i in range(15)]   # 0.55..0.90 step 0.025
    grid = []
    best = None
    for ft in fuzzy_grid:
        for et in embed_grid:
            m = score(sigs, index, ft, et)
            grid.append((ft, et, m["accuracy"], m["precision"], m["recall"], m["false_accept"]))
            if best is None or (m["accuracy"], m["precision"]) > (best[2], best[3]):
                best = (ft, et, m["accuracy"], m["precision"], m["recall"], m["false_accept"])

    # Table 1: best embedding threshold for each fuzzy value.
    lines = ["### best embed per fuzzy",
             "| fuzzy | embed | accuracy | precision | recall |", "|---|---|---|---|---|"]
    for ft in fuzzy_grid:
        b = max((g for g in grid if g[0] == ft), key=lambda g: (g[2], g[3]))
        lines.append(f"| {b[0]} | {b[1]:.3f} | {b[2]:.3f} | {b[3]:.3f} | {b[4]:.3f} |")

    # Table 2: the embed tradeoff curve at the best fuzzy — where precision vs recall trade.
    bf = best[0]
    lines += ["", f"### embed curve at fuzzy>={bf}",
              "| embed | accuracy | precision | recall | false_accepts |", "|---|---|---|---|---|"]
    for g in sorted((g for g in grid if g[0] == bf), key=lambda g: g[1]):
        lines.append(f"| {g[1]:.3f} | {g[2]:.3f} | {g[3]:.3f} | {g[4]:.3f} | {g[5]} |")
    return best, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(GOLDEN))
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    ap.add_argument("--fuzzy", type=float, default=config.FUZZY_THRESHOLD)
    ap.add_argument("--embed", type=float, default=config.EMBED_THRESHOLD)
    ap.add_argument("--sweep", action="store_true", help="grid-tune thresholds on the split")
    ap.add_argument("--enqueue", action="store_true",
                    help="also run the real normalizer so unresolved_skills accumulates")
    ap.add_argument("--no-embeddings", action="store_true")
    ap.add_argument("--ci-gate", action="store_true",
                    help="exit non-zero if the spec's CI gates fail (for GitHub Actions)")
    args = ap.parse_args()

    rows = load_rows(Path(args.csv), args.split)
    if not rows:
        raise SystemExit(f"no rows for split={args.split}")

    conn = db.connect(config.DB_PATH)
    index = SkillIndex.load(conn)
    taxonomy_n = len(index.meta)
    embedder = None
    if not args.no_embeddings and index.has_embeddings:
        from skilldelta_norm.embeddings import get_embedder
        embedder = get_embedder()

    sigs = compute_signals(rows, index, embedder)

    # Self-check: the analytic decision must match the real normalizer at the set thresholds.
    norm = SkillNormalizer(conn, index=index, embedder=embedder,
                           fuzzy_threshold=args.fuzzy, embed_threshold=args.embed,
                           enable_embedding=not args.no_embeddings, enqueue=False)
    for s in sigs[:60]:                         # sample to keep it cheap
        sid, _ = decide(s, index, args.fuzzy, args.embed)
        real = norm.normalize(s.row["raw_string"])
        real_id = real.skill_id if real else None
        assert sid == real_id, f"drift on {s.row['raw_string']!r}: analytic={sid} real={real_id}"

    if args.sweep:
        best, lines = sweep(sigs, index)
        print("\n== Threshold sweep ==")
        print("\n".join(lines))
        print(f"\nbest joint: fuzzy>={best[0]} embed>={best[1]:.3f} "
              f"-> accuracy {best[2]:.3f} precision {best[3]:.3f} recall {best[4]:.3f} "
              f"false_accepts={best[5]}")
        RESULTS.mkdir(exist_ok=True)
        out = RESULTS / f"threshold_sweep_{date.today()}.md"
        out.write_text(
            f"# Threshold sweep — {date.today()} — split={args.split} — {len(rows)} rows\n\n"
            + "\n".join(lines)
            + f"\n\n**best joint:** fuzzy>={best[0]} embed>={best[1]:.2f} "
              f"→ accuracy {best[2]:.3f}, precision {best[3]:.3f}, recall {best[4]:.3f}\n",
            encoding="utf-8",
        )
        print(f"[written] {out}")
        return

    m = score(sigs, index, args.fuzzy, args.embed)
    print_report(m, args.fuzzy, args.embed, taxonomy_n)

    RESULTS.mkdir(exist_ok=True)
    artifact = {
        "date": datetime.now(timezone.utc).isoformat(),
        "split": args.split, "rows": len(rows), "taxonomy_skills": taxonomy_n,
        "fuzzy_threshold": args.fuzzy, "embed_threshold": args.embed,
        "metrics": {k: m[k] for k in ("accuracy", "precision", "recall", "tp", "wrong",
                                      "missed", "false_accept", "tn", "negatives",
                                      "taxonomy_gap_correct", "taxonomy_gap_total")},
        "per_tier": m["per_tier"], "per_category": m["per_cat"],
        "failures": [
            {"raw": r, "expected": e, "got": g, "tier": t, "category": c}
            for r, e, g, t, c in m["failures"]
        ],
    }
    jpath = RESULTS / f"{date.today()}.json"
    jpath.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(f"[written] {jpath}")

    if args.enqueue:
        n = SkillNormalizer(conn, index=index, embedder=embedder,
                            fuzzy_threshold=args.fuzzy, embed_threshold=args.embed,
                            enable_embedding=not args.no_embeddings, enqueue=True)
        n.normalize_many([r["raw_string"] for r in rows])
        print(f"[enqueue] unresolved_skills now holds "
              f"{db.counts(conn)['unresolved']} rows (nonsense strings)")

    if args.ci_gate:
        dangerous = m["per_cat"].get("dangerous_short", {"n": 0, "correct": 0})
        dangerous_acc = dangerous["correct"] / dangerous["n"] if dangerous["n"] else 1.0
        gates = {
            "accuracy>=0.90": m["accuracy"] >= 0.90,
            "dangerous_short>=0.90": dangerous_acc >= 0.90,
            "false_accepts<=5": m["false_accept"] <= 5,
        }
        print("\nCI gates:")
        for name, ok in gates.items():
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not all(gates.values()):
            raise SystemExit("CI gate failed — see failures above")
        print("all gates passed.")


if __name__ == "__main__":
    main()
