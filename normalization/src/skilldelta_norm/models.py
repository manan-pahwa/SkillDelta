"""Typed results for the cascade — the contract downstream features consume.

Mirrors the guide §2 pseudocode: `normalize(raw) -> NormalizedSkill | None`, where the
result carries the matched skill id, which tier matched, and a confidence score.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class MatchMethod(str, Enum):
    """Which cascade tier produced a match (recorded for the explainability view)."""

    EXACT = "exact"
    FUZZY = "fuzzy"
    EMBEDDING = "embedding"


class NormalizedSkill(BaseModel):
    """A raw skill string successfully linked to a canonical vocabulary entry."""

    skill_id: int
    canonical_name: str
    method: MatchMethod
    confidence: float = Field(ge=0.0, le=1.0)
    raw: str
    # The alias/canonical surface string that actually matched (explainability).
    matched_on: Optional[str] = None
    category: Optional[str] = None
    esco_uri: Optional[str] = None
