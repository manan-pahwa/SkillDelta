"""Skill Delta — Normalization Cascade (build guide §2).

Entity-linking layer that maps messy skill strings onto canonical vocabulary IDs.

    from skilldelta_norm import normalize
    normalize("react js")   # -> NormalizedSkill(canonical_name='React', method='fuzzy', ...)
"""

from .cascade import SkillNormalizer, get_default_normalizer, normalize
from .models import MatchMethod, NormalizedSkill
from .store import SkillIndex, SkillMeta
from .text import clean, keys, squash

__all__ = [
    "normalize",
    "SkillNormalizer",
    "get_default_normalizer",
    "NormalizedSkill",
    "MatchMethod",
    "SkillIndex",
    "SkillMeta",
    "clean",
    "squash",
    "keys",
]
