"""Tiny local exemplar index used by the teacher montage.

No vector database is needed for a few thousand public exemplars. The index
stores normalized embeddings and refuses paths that look Arizona-evaluation
derived, so retrieval cannot smuggle labels into training.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from .corpus import path_violations

MAX_INDEXED: Final[int] = 20_000


@dataclass(frozen=True, slots=True)
class Exemplar:
    exemplar_id: str
    path: str
    label: str
    source: str
    embedding: np.ndarray


class RetrievalIndex:
    """Cosine top-k exemplar index with persistence."""

    def __init__(self) -> None:
        self._items: list[Exemplar] = []
        self._matrix: np.ndarray | None = None

    def add(
        self,
        exemplar_id: str,
        embedding: np.ndarray,
        *,
        path: str = "",
        label: str = "",
        source: str = "",
    ) -> None:
        if path_violations(path):
            msg = f"refusing Arizona/evaluation exemplar path: {path}"
            raise ValueError(msg)
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm <= 0:
            return
        self._items.append(
            Exemplar(
                exemplar_id=exemplar_id,
                path=path,
                label=label,
                source=source,
                embedding=(vector / norm).astype(np.float32),
            )
        )
        if len(self._items) > MAX_INDEXED:
            self._items = self._items[-MAX_INDEXED:]
        self._matrix = None

    def _ensure_matrix(self) -> np.ndarray:
        if self._matrix is None:
            if not self._items:
                self._matrix = np.zeros((0, 1), dtype=np.float32)
            else:
                self._matrix = np.stack([item.embedding for item in self._items])
        return self._matrix

    def search(self, embedding: np.ndarray, *, k: int = 6) -> list[tuple[float, Exemplar]]:
        matrix = self._ensure_matrix()
        if matrix.size == 0:
            return []
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm <= 0:
            return []
        scores = matrix @ (vector / norm)
        order = np.argsort(-scores)[: min(k, len(self._items))]
        return [(float(scores[index]), self._items[index]) for index in order]

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "ids": [item.exemplar_id for item in self._items],
            "paths": [item.path for item in self._items],
            "labels": [item.label for item in self._items],
            "sources": [item.source for item in self._items],
            "embeddings": self._ensure_matrix(),
        }
        np.savez_compressed(path, **payload)
        return path

    @classmethod
    def load(cls, path: Path) -> RetrievalIndex:
        index = cls()
        with np.load(path) as data:
            embeddings = data["embeddings"]
            for row, embedding in enumerate(embeddings):
                index.add(
                    str(data["ids"][row]),
                    embedding,
                    path=str(data["paths"][row]),
                    label=str(data["labels"][row]),
                    source=str(data["sources"][row]),
                )
        return index

    def summary(self) -> dict[str, Any]:
        return {"exemplars": len(self._items), "dim": int(self._ensure_matrix().shape[1])}


def write_retrieval_report(index: RetrievalIndex, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index.summary(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
