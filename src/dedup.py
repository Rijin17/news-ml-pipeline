"""Near-duplicate detection for news articles.

News feeds are noisy: the same story shows up reworded across outlets.
This module finds near-duplicates two ways so you can talk through the
tradeoff in an interview:

  1. MinHash + LSH  -> cheap, scales to millions, lexical overlap.
  2. Embedding cosine -> semantic, catches rewrites MinHash misses,
                          heavier compute.

Default path is MinHash because it has no model download and is the
honest "first thing you reach for at scale" answer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Set
import re
import hashlib


_WORD_RE = re.compile(r"[a-z0-9]+")


def _shingles(text: str, k: int = 5) -> Set[str]:
    tokens = _WORD_RE.findall(text.lower())
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def _hash(s: str, seed: int) -> int:
    h = hashlib.md5(f"{seed}:{s}".encode()).hexdigest()
    return int(h, 16)


@dataclass
class DuplicatePair:
    i: int
    j: int
    similarity: float


class MinHashDeduper:
    """Estimates Jaccard similarity between articles via MinHash signatures."""

    def __init__(self, num_perm: int = 128, k: int = 3, threshold: float = 0.25):
        self.num_perm = num_perm
        self.k = k
        self.threshold = threshold

    def _signature(self, text: str) -> List[int]:
        shingles = _shingles(text, self.k)
        if not shingles:
            return [0] * self.num_perm
        return [min(_hash(s, seed) for s in shingles) for seed in range(self.num_perm)]

    @staticmethod
    def _est_jaccard(sig_a: List[int], sig_b: List[int]) -> float:
        matches = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
        return matches / len(sig_a)

    def find_duplicates(self, texts: List[str]) -> List[DuplicatePair]:
        sigs = [self._signature(t) for t in texts]
        pairs: List[DuplicatePair] = []
        for i in range(len(sigs)):
            for j in range(i + 1, len(sigs)):
                sim = self._est_jaccard(sigs[i], sigs[j])
                if sim >= self.threshold:
                    pairs.append(DuplicatePair(i, j, round(sim, 3)))
        return sorted(pairs, key=lambda p: p.similarity, reverse=True)


class EmbeddingDeduper:
    """Semantic near-dup detection via sentence-transformer cosine similarity."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", threshold: float = 0.8):
        self.model_name = model_name
        self.threshold = threshold
        self._model = None

    def _ensure_loaded(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)

    def find_duplicates(self, texts: List[str]) -> List[DuplicatePair]:
        self._ensure_loaded()
        import numpy as np

        emb = self._model.encode(texts, normalize_embeddings=True)
        sim = emb @ emb.T
        pairs: List[DuplicatePair] = []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                s = float(sim[i, j])
                if s >= self.threshold:
                    pairs.append(DuplicatePair(i, j, round(s, 3)))
        return sorted(pairs, key=lambda p: p.similarity, reverse=True)
