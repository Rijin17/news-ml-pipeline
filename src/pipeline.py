"""End-to-end news ML pipeline: ingest -> dedup -> NER -> rank.

This is the module a reviewer should read first. It shows how the three
components compose into one flow over a list of raw articles.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Any

from .ner import NewsNER, Entity
from .dedup import MinHashDeduper
from .ranking import ArticleRanker, Article, RankedArticle


@dataclass
class PipelineResult:
    ranked: List[RankedArticle]
    entities: Dict[str, List[Entity]]
    duplicate_groups: List[List[str]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ranked": [
                {
                    "id": r.article.id,
                    "title": r.article.title,
                    "score": r.score,
                    "lexical": r.lexical,
                    "semantic": r.semantic,
                    "freshness": r.freshness,
                }
                for r in self.ranked
            ],
            "entities": {k: [e.to_dict() for e in v] for k, v in self.entities.items()},
            "duplicate_groups": self.duplicate_groups,
        }


def _cluster(pairs, ids: List[str]) -> List[List[str]]:
    """Union-find over duplicate pairs -> dedup clusters."""
    parent = {i: i for i in range(len(ids))}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        ra, rb = find(p.i), find(p.j)
        if ra != rb:
            parent[ra] = rb

    groups: Dict[int, List[str]] = {}
    for idx in range(len(ids)):
        root = find(idx)
        groups.setdefault(root, []).append(ids[idx])
    return [g for g in groups.values() if len(g) > 1]


class NewsPipeline:
    def __init__(self, dedup_threshold: float = 0.6, use_embeddings: bool = False):
        self.ner = NewsNER()
        self.deduper = MinHashDeduper(threshold=dedup_threshold)
        self.ranker = ArticleRanker(use_embeddings=use_embeddings)

    def run(self, articles: List[Article], query: str) -> PipelineResult:
        texts = [a.text for a in articles]
        ids = [a.id for a in articles]

        dup_pairs = self.deduper.find_duplicates(texts)
        dup_groups = _cluster(dup_pairs, ids)

        entities = {a.id: self.ner.extract(a.text) for a in articles}
        ranked = self.ranker.rank(query, articles)

        return PipelineResult(ranked=ranked, entities=entities, duplicate_groups=dup_groups)
