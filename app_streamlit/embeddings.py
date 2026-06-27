from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from app_streamlit.config import EMBEDDING_MODELS
from app_streamlit.config import load_environment


@dataclass(frozen=True)
class EmbeddingSummary:
    model_name: str
    dimensions: int
    seconds: float
    sample_count: int


def _prefix_for_model(model_name: str, texts: list[str], is_query: bool) -> list[str]:
    if "multilingual-e5" not in model_name.lower():
        return texts
    prefix = "query: " if is_query else "passage: "
    return [prefix + text for text in texts]


class EmbeddingModel:
    def __init__(self, model_name: str):
        load_environment()
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        values = self.model.encode(
            _prefix_for_model(self.model_name, texts, is_query=False),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(values, dtype="float32")

    def encode_query(self, text: str) -> list[float]:
        values = self.model.encode(
            _prefix_for_model(self.model_name, [text], is_query=True),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(values[0], dtype="float32").tolist()


@lru_cache(maxsize=4)
def get_embedding_model(model_name: str) -> EmbeddingModel:
    return EmbeddingModel(model_name)


def compare_embedding_models(texts: list[str], models: list[str] | None = None) -> list[EmbeddingSummary]:
    summaries: list[EmbeddingSummary] = []
    sample = texts[: min(25, len(texts))]
    for model_name in models or EMBEDDING_MODELS:
        start = time.perf_counter()
        model = get_embedding_model(model_name)
        embeddings = model.encode_documents(sample)
        summaries.append(
            EmbeddingSummary(
                model_name=model_name,
                dimensions=int(embeddings.shape[1]),
                seconds=round(time.perf_counter() - start, 3),
                sample_count=len(sample),
            )
        )
    return summaries
