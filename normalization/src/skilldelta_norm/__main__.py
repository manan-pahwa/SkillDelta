"""CLI: normalize skill strings from the terminal.

    python -m skilldelta_norm "react js" "sklearn" "k8s" "C++" "dockr"
"""

from __future__ import annotations

import sys

from .cascade import SkillNormalizer


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print('usage: python -m skilldelta_norm "<skill>" [<skill> ...]')
        return
    norm = SkillNormalizer(enqueue=False)
    for raw, res in zip(argv, norm.normalize_many(argv)):
        if res:
            print(f"{raw!r:26} -> {res.canonical_name:34} [{res.method.value:9}] {res.confidence:.3f}")
        else:
            print(f"{raw!r:26} -> UNRESOLVED")


if __name__ == "__main__":
    main()
