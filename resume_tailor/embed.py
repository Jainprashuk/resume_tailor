"""
Optional semantic similarity, used to break ties keyword matching can't see
("built dashboards" vs a JD asking for "data visualisation").

Tailoring works without it. When fastembed is installed (`pip install
fastembed`, CPU-only via ONNX, runs on the Oracle ARM box) it loads a small
local model: free, offline, a few ms per bullet.
"""

from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    def similarity(self, a: str, b: str) -> float: ...


class FastEmbedder:
    MODEL = "BAAI/bge-small-en-v1.5"

    def __init__(self, model: str = MODEL):
        from fastembed import TextEmbedding  # imported lazily: optional dependency

        self._model = TextEmbedding(model)
        self._cache: dict[str, list[float]] = {}

    def _vec(self, text: str) -> list[float]:
        if text not in self._cache:
            self._cache[text] = list(next(iter(self._model.embed([text]))))
        return self._cache[text]

    def similarity(self, a: str, b: str) -> float:
        va, vb = self._vec(a), self._vec(b)
        dot = sum(x * y for x, y in zip(va, vb))
        na = sum(x * x for x in va) ** 0.5
        nb = sum(y * y for y in vb) ** 0.5
        return dot / (na * nb) if na and nb else 0.0


def load_default() -> Embedder | None:
    try:
        return FastEmbedder()
    except ImportError:
        return None
