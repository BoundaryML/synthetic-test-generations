"""Embedding-based similarity search for test scenarios."""

from __future__ import annotations

import json
import math
from pathlib import Path

from google import genai

from models import TestScenario

EMBEDDING_MODEL = "gemini-embedding-001"


def _embed_text(scenario: TestScenario) -> str:
    """Build the text string we embed for a scenario."""
    chat_preview = " ".join(
        f"{m.role}: {m.content}" for m in scenario.chat_history[:4]
    )
    return (
        f"{scenario.persona}. "
        f"Age {scenario.age}, gender {scenario.gender.value}. "
        f"Conversation: {chat_preview}"
    )


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class EmbeddingStore:
    """Stores and queries embeddings for test scenarios.

    Embeddings are persisted in a JSON sidecar file next to the CSV.
    Format: { scenario_id: [float, ...] }
    """

    def __init__(self, store_path: Path) -> None:
        self.store_path = store_path
        self._client = genai.Client()
        self._cache: dict[str, list[float]] = self._load()

    def _load(self) -> dict[str, list[float]]:
        if self.store_path.exists():
            return json.loads(self.store_path.read_text())
        return {}

    def _save(self) -> None:
        self.store_path.write_text(json.dumps(self._cache))

    def _get_embeddings_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        result = self._client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
        )
        return [list(e.values) for e in result.embeddings]

    def _get_embedding(self, text: str) -> list[float]:
        return self._get_embeddings_batch([text])[0]

    def ensure_embedded(self, scenarios: list[TestScenario]) -> int:
        """Embed any scenarios missing from the store. Returns count of new embeddings."""
        missing = [s for s in scenarios if s.id not in self._cache]
        if not missing:
            return 0
        texts = [_embed_text(s) for s in missing]
        embeddings = self._get_embeddings_batch(texts)
        for scenario, emb in zip(missing, embeddings):
            self._cache[scenario.id] = emb
        # Clean out stale IDs
        live_ids = {s.id for s in scenarios}
        self._cache = {k: v for k, v in self._cache.items() if k in live_ids}
        self._save()
        return len(missing)

    def embed_scenario(self, scenario: TestScenario) -> None:
        """Embed a single scenario and save."""
        text = _embed_text(scenario)
        self._cache[scenario.id] = self._get_embedding(text)
        self._save()

    def remove(self, scenario_id: str) -> None:
        """Remove an embedding."""
        self._cache.pop(scenario_id, None)
        self._save()

    def find_similar(
        self, query: str, scenarios: list[TestScenario], threshold: float = 0.5, top_k: int = 5
    ) -> list[tuple[TestScenario, float]]:
        """Find scenarios similar to a free-text query.

        Returns list of (scenario, similarity_score) sorted by score descending.
        Only includes results above the threshold.
        """
        query_emb = self._get_embedding(query)
        results: list[tuple[TestScenario, float]] = []
        for s in scenarios:
            if s.id not in self._cache:
                continue
            score = _cosine_similarity(query_emb, self._cache[s.id])
            if score >= threshold:
                results.append((s, score))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]
