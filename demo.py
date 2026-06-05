"""Run the full pipeline over the bundled sample articles.

    python demo.py "apple machine learning news"

NER requires the transformers model (downloads on first run). Dedup and
ranking run with no download. Pass --no-ner to skip the model entirely.
"""
import argparse
import json
import os
from datetime import datetime

from src.ranking import Article
from src.dedup import MinHashDeduper
from src.ranking import ArticleRanker


def load_articles(path):
    with open(path) as f:
        raw = json.load(f)
    arts = []
    for r in raw:
        pub = None
        if r.get("published"):
            pub = datetime.fromisoformat(r["published"].replace("Z", "+00:00"))
        arts.append(Article(id=r["id"], title=r["title"], body=r["body"], published=pub))
    return arts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?", default="apple machine learning news")
    ap.add_argument("--no-ner", action="store_true")
    args = ap.parse_args()

    here = os.path.dirname(__file__)
    arts = load_articles(os.path.join(here, "data", "sample_articles.json"))

    print(f"\nQuery: {args.query!r}\n")

    print("== Near-duplicate groups ==")
    deduper = MinHashDeduper()
    pairs = deduper.find_duplicates([a.text for a in arts])
    for p in pairs:
        print(f"  {arts[p.i].id} ~ {arts[p.j].id}  (sim={p.similarity})")

    print("\n== Ranking ==")
    ranker = ArticleRanker(use_embeddings=False)
    for r in ranker.rank(args.query, arts):
        print(f"  {r.score:.3f}  [{r.article.id}] {r.article.title}")

    if not args.no_ner:
        print("\n== Entities (top article) ==")
        from src.ner import NewsNER

        ner = NewsNER()
        top = ranker.rank(args.query, arts)[0].article
        for e in ner.extract(top.text):
            print(f"  {e.label:6s} {e.score:.2f}  {e.text}")


if __name__ == "__main__":
    main()
