"""Relevance ranking for news articles given a user query / topic.

Combines a lexical signal (BM25-style term scoring) with an optional
semantic signal (embedding cosine), then a freshness decay. The blend
weights are exposed so you can explain how you'd tune them against
click/engagement data in production.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import math
import re
from datetime import datetime, timezone

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tok(s: str) -> List[str]:
    return _WORD_RE.findall(s.lower())


@dataclass
class Article:
    id: str
    title: str
    body: str
    published: Optional[datetime] = None

    @property
    def text(self) -> str:
        return f"{self.title}. {self.body}"


@dataclass
class RankedArticle:
    article: Article
    score: float
    lexical: float
    semantic: float
    freshness: float


class BM25:
    """Minimal BM25 over a fixed corpus."""

    def __init__(self, corpus_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.corpus = corpus_tokens
        self.N = len(corpus_tokens)
        self.avgdl = sum(len(d) for d in corpus_tokens) / max(self.N, 1)
        self.df: dict = {}
        for doc in corpus_tokens:
            for term in set(doc):
                self.df[term] = self.df.get(term, 0) + 1

    def _idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def score(self, query: List[str], doc_idx: int) -> float:
        doc = self.corpus[doc_idx]
        if not doc:
            return 0.0
        freqs: dict = {}
        for t in doc:
            freqs[t] = freqs.get(t, 0) + 1
        dl = len(doc)
        s = 0.0
        for term in query:
            if term not in freqs:
                continue
            tf = freqs[term]
            num = tf * (self.k1 + 1)
            den = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            s += self._idf(term) * num / den
        return s


def _freshness(published: Optional[datetime], half_life_hours: float = 36.0) -> float:
    if published is None:
        return 0.5
    now = datetime.now(timezone.utc)
    if published.tzinfo is None:
        published = published.replace(tzinfo=timezone.utc)
    age_h = max((now - published).total_seconds() / 3600.0, 0.0)
    return math.pow(0.5, age_h / half_life_hours)


class ArticleRanker:
    def __init__(self, w_lexical: float = 0.5, w_semantic: float = 0.3, w_fresh: float = 0.2,
                 use_embeddings: bool = False, model_name: str = "all-MiniLM-L6-v2"):
        self.w_lex, self.w_sem, self.w_fresh = w_lexical, w_semantic, w_fresh
        self.use_embeddings = use_embeddings
        self.model_name = model_name
        self._model = None

    def _embed(self, texts: List[str]):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model.encode(texts, normalize_embeddings=True)

    @staticmethod
    def _minmax(xs: List[float]) -> List[float]:
        if not xs:
            return xs
        lo, hi = min(xs), max(xs)
        if hi - lo < 1e-9:
            return [0.0 for _ in xs]
        return [(x - lo) / (hi - lo) for x in xs]

    def rank(self, query: str, articles: List[Article]) -> List[RankedArticle]:
        if not articles:
            return []
        corpus_tokens = [_tok(a.text) for a in articles]
        bm25 = BM25(corpus_tokens)
        q = _tok(query)
        lex_raw = [bm25.score(q, i) for i in range(len(articles))]
        lex = self._minmax(lex_raw)

        if self.use_embeddings:
            import numpy as np

            doc_emb = self._embed([a.text for a in articles])
            q_emb = self._embed([query])[0]
            sem = [float(np.dot(d, q_emb)) for d in doc_emb]
        else:
            sem = [0.0] * len(articles)

        fresh = [_freshness(a.published) for a in articles]

        ranked: List[RankedArticle] = []
        for i, a in enumerate(articles):
            score = self.w_lex * lex[i] + self.w_sem * sem[i] + self.w_fresh * fresh[i]
            ranked.append(RankedArticle(a, round(score, 4), round(lex[i], 4),
                                        round(sem[i], 4), round(fresh[i], 4)))
        return sorted(ranked, key=lambda r: r.score, reverse=True)
