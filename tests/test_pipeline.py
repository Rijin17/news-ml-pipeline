"""Tests that run on CPU with no model download.

NER is mocked so CI stays fast; dedup and ranking are tested for real
since they're pure Python.
"""
import sys
import os
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.dedup import MinHashDeduper
from src.ranking import ArticleRanker, Article
from src.pipeline import _cluster


def test_minhash_finds_near_duplicates():
    texts = [
        "apple expands machine learning team for news and books in cupertino",
        "apple grows machine learning team for news and books located in cupertino",
        "the federal reserve held interest rates steady this week citing inflation",
    ]
    d = MinHashDeduper(threshold=0.3)
    pairs = d.find_duplicates(texts)
    assert any({p.i, p.j} == {0, 1} for p in pairs), "should flag 0 and 1 as near-dups"
    assert not any(2 in (p.i, p.j) for p in pairs), "unrelated article should not match"


def test_ranking_orders_relevant_first():
    arts = [
        Article("x", "Federal Reserve holds rates", "inflation data dependent committee"),
        Article("y", "Apple machine learning news books", "apple news books curation ranking ml"),
    ]
    r = ArticleRanker(use_embeddings=False)
    ranked = r.rank("apple machine learning news", arts)
    assert ranked[0].article.id == "y"


def test_freshness_prefers_recent():
    old = Article("old", "apple ml", "apple machine learning",
                  published=datetime(2020, 1, 1, tzinfo=timezone.utc))
    new = Article("new", "apple ml", "apple machine learning",
                  published=datetime.now(timezone.utc))
    r = ArticleRanker(w_lexical=0.0, w_semantic=0.0, w_fresh=1.0)
    ranked = r.rank("apple", [old, new])
    assert ranked[0].article.id == "new"


def test_cluster_union_find():
    from src.dedup import DuplicatePair

    ids = ["a", "b", "c", "d"]
    pairs = [DuplicatePair(0, 1, 0.9), DuplicatePair(1, 2, 0.8)]
    groups = _cluster(pairs, ids)
    assert len(groups) == 1
    assert set(groups[0]) == {"a", "b", "c"}


if __name__ == "__main__":
    test_minhash_finds_near_duplicates()
    test_ranking_orders_relevant_first()
    test_freshness_prefers_recent()
    test_cluster_union_find()
    print("all tests passed")
