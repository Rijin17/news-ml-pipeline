"""Named-entity recognition over news article text.

Wraps a pretrained transformer token-classification model and groups
sub-word predictions back into clean entity spans. Defaults to a
DistilBERT NER model so the repo runs on CPU without a download wall.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "dslim/bert-base-NER"


@dataclass
class Entity:
    text: str
    label: str
    score: float
    start: int
    end: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class NewsNER:
    """Extracts PERSON / ORG / LOC / MISC entities from article text.

    Lazy-loads the model so importing the module is cheap (useful in
    tests and in the dashboard, which imports everything up front).
    """

    def __init__(self, model_name: str = _DEFAULT_MODEL, device: int = -1):
        self.model_name = model_name
        self.device = device
        self._pipe = None

    def _ensure_loaded(self):
        if self._pipe is None:
            from transformers import pipeline  # imported lazily on purpose

            logger.info("loading NER model %s", self.model_name)
            self._pipe = pipeline(
                "token-classification",
                model=self.model_name,
                aggregation_strategy="simple",
                device=self.device,
            )

    def extract(self, text: str, min_score: float = 0.85) -> List[Entity]:
        if not text or not text.strip():
            return []
        self._ensure_loaded()
        raw = self._pipe(text)
        out: List[Entity] = []
        for r in raw:
            if r["score"] < min_score:
                continue
            out.append(
                Entity(
                    text=r["word"].strip(),
                    label=r["entity_group"],
                    score=round(float(r["score"]), 4),
                    start=int(r["start"]),
                    end=int(r["end"]),
                )
            )
        return out

    def extract_batch(self, texts: List[str], min_score: float = 0.85) -> List[List[Entity]]:
        return [self.extract(t, min_score=min_score) for t in texts]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ner = NewsNER()
    sample = (
        "Apple unveiled a new machine learning team in Cupertino, "
        "with Tim Cook praising the work on Apple News and Apple Books."
    )
    for e in ner.extract(sample):
        print(f"{e.label:6s} {e.score:.3f}  {e.text}")
