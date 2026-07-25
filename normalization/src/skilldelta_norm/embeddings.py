"""Tier-3 embedder wrapper around sentence-transformers.

Isolated here so the rest of the package (store, cascade, tests) imports cleanly without
requiring torch. The model is loaded lazily on first use, and vectors are L2-normalized
at encode time so downstream cosine similarity is a plain dot product.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .config import EMBED_MODEL


class Embedder:
    def __init__(self, model_name: str = EMBED_MODEL):
        self.model_name = model_name
        self._model = None  # loaded on first encode()

    def _ensure(self):
        if self._model is None:
            # Imported lazily: a caller that never reaches Tier 3 never needs torch.
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: Sequence[str], *, batch_size: int = 64,
               show_progress_bar: bool = False) -> np.ndarray:
        model = self._ensure()
        vecs = model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,      # unit vectors -> cosine == dot product
            convert_to_numpy=True,
            show_progress_bar=show_progress_bar,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


_default: Optional[Embedder] = None


def get_embedder() -> Embedder:
    """Process-wide lazy singleton so the model is loaded at most once."""
    global _default
    if _default is None:
        _default = Embedder()
    return _default
