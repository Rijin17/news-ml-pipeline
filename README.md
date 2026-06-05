# news-ml-pipeline

A compact, end-to-end machine-learning pipeline for **news content** that
covers the four tasks news platforms actually care about:

1. **Text extraction & Named-Entity Recognition** — pull people, orgs, and
   locations out of article text with a pretrained transformer.
2. **Near-duplicate detection** — collapse syndicated / reworded versions of
   the same story.
3. **Relevance ranking** — order articles for a query/topic using a lexical +
   (optional) semantic + freshness blend.
4. **Orchestration** — compose all three into one pipeline over a feed.

It's intentionally small and readable: every component is one file, runs on
CPU, and is built so the design tradeoffs are easy to explain.

## Why these tasks

These map directly to the problems news/recommendation systems solve at scale:
entity extraction feeds topic pages and knowledge panels; dedup keeps a feed
from showing the same wire story five times; ranking decides what a reader
sees first.

## Quickstart

```bash
pip install -r requirements.txt

# dedup + ranking only (no model download)
python demo.py "apple machine learning news" --no-ner

# full pipeline incl. NER (downloads a ~400MB model on first run)
python demo.py "apple machine learning news"

# tests (pure-python paths, no download)
python tests/test_pipeline.py
```

## Components

### `src/ner.py` — Named-Entity Recognition
Wraps a HuggingFace token-classification pipeline (`dslim/bert-base-NER` by
default) with sub-word aggregation and a confidence floor. Model loads lazily
so imports stay cheap.

### `src/dedup.py` — Near-duplicate detection
Two strategies, deliberately:
- **`MinHashDeduper`** — word-shingle MinHash estimating Jaccard similarity.
  Cheap, scales to millions, catches *lexical* near-dups (syndicated stories,
  light edits).
- **`EmbeddingDeduper`** — sentence-transformer cosine similarity. Heavier, but
  catches *semantic* rewrites that MinHash misses.

The two exist to make the precision/cost tradeoff explicit. In the bundled
sample, the syndicated pair (`a4`/`a6`) is caught by MinHash, while the
heavily-reworded Apple stories (`a1`/`a2`/`a5`) are the case that motivates the
embedding path.

### `src/ranking.py` — Relevance ranking
- **BM25** lexical scoring implemented from scratch.
- Optional **semantic** cosine signal via embeddings.
- **Freshness** exponential decay (configurable half-life).
- Final score is a weighted blend; weights are constructor args so you can tune
  them against engagement data.

### `src/pipeline.py` — Orchestration
Runs dedup (with union-find clustering), NER, and ranking over an article list
and returns a structured `PipelineResult`.

## Design notes / what I'd do next

- **Scaling dedup:** the current MinHash does all-pairs comparison (O(n²)). The
  production move is LSH banding to get candidate pairs in near-linear time.
- **Ranking:** the linear blend is a baseline; the next step is a learned
  ranker (LambdaMART / a small neural reranker) trained on click data.
- **NER:** fine-tuning on in-domain news text would lift entity quality over the
  generic pretrained model.

## Tested

Dedup, ranking, freshness, and clustering are covered by `tests/test_pipeline.py`
and run without any model download. The NER path uses standard `transformers`
APIs; run it locally where `huggingface.co` is reachable to pull the model.
