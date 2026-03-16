"""
Dataset utils for the memory retriever clustering.

For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
"""

import gzip
import json
import os
from functools import lru_cache
from typing import Callable, Iterable, List, Tuple

import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"

Dataset = Iterable[Tuple[List[str], np.ndarray]]


@lru_cache
def load_embedder(
    embedder_name: str = DEFAULT_EMBEDDER,
    batch_size: int = 2048,
) -> Callable[[List[str]], np.ndarray]:
    embedder = SentenceTransformer(embedder_name)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = embedder.to(device).to(torch.bfloat16)

    def embed_fn(texts: List[str]) -> np.ndarray:
        embeddings = embedder.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
        )
        return embeddings

    return embed_fn


def load_hf_dataset(
    dataset_name: str,
    embedder_name: str,
    from_doc: int,
    to_doc: int,
    batch_size: int,
    seed: int = 0,
    max_char_per_doc: int = 4096,
) -> Dataset:
    """Load a dataset from hugging face."""
    embedder = load_embedder(embedder_name)

    dataset = load_dataset(dataset_name, split="train", streaming=True)
    dataset = dataset.skip(from_doc)
    dataset = dataset.take(to_doc - from_doc)
    dataset = dataset.shuffle(seed=seed)

    for docs in dataset.iter(batch_size):
        texts = docs.get("text", "")
        embeddings = embedder([t[:max_char_per_doc] for t in texts])
        yield texts, embeddings


def cache_dataset(
    dataset: Dataset,
    cache_path: str,
    text_pattern="texts_%08d",
    embed_pattern="emb_%08d",
):
    """Cache dataset arrays to disk as compressed np + json files."""
    cache = DatasetCache(cache_path, text_pattern, embed_pattern)
    for texts, embeddings in dataset:
        cache.add(texts, embeddings)
    cache.flush()


class DatasetCache:

    def __init__(
        self,
        cache_path: str,
        text_pattern="texts_%08d",
        embed_pattern="emb_%08d",
        buffer_size=32768,
    ):
        self._texts = []
        self._embeddings = None

        self._cache_path = cache_path
        self._text_pattern = text_pattern
        self._embed_pattern = embed_pattern
        self._buffer_size = buffer_size
        self._idx = 0

        os.makedirs(cache_path, exist_ok=True)

    def add(self, texts, embeddings):
        self._texts.extend(texts)
        self._embeddings = (
            embeddings.copy()
            if self._embeddings is None
            else np.concatenate((self._embeddings, embeddings))
        )
        if len(self._texts) >= self._buffer_size:
            self.flush()

    def flush(self):
        if self._texts:
            # Save texts as jsonl.gz
            text_path = os.path.join(
                self._cache_path,
                self._text_pattern % self._idx + ".jsonl.gz",
            )
            with gzip.open(text_path, "wt", encoding="utf-8") as f:
                for text in self._texts:
                    json_record = json.dumps({"text": text})
                    f.write(json_record + "\n")

            # Save embeddings as npy.gz
            embed_path = os.path.join(
                self._cache_path,
                self._embed_pattern % self._idx + ".npy.gz",
            )
            with gzip.open(embed_path, "wb") as f:
                np.save(f, self._embeddings)

            self._idx += 1
            self._texts = []
            self._embeddings = None

    def __del__(self):
        self.flush()


def load_cached_dataset(
    cache_path: str,
    text_pattern="texts_%08d",
    embed_pattern="emb_%08d",
    load_texts=True,
) -> Dataset:
    """Load a dataset from cached compressed numpy files."""
    idx = 0
    while True:
        text_path = os.path.join(cache_path, text_pattern % idx + ".jsonl.gz")
        embed_path = os.path.join(cache_path, embed_pattern % idx + ".npy.gz")

        if not os.path.exists(embed_path) and not os.path.exists(text_path):
            break

        # Load embeddings from npy.gz
        with gzip.open(embed_path, "rb") as f:
            embeddings = np.load(f)

        # Load texts from jsonl.gz
        texts = [""] * len(embeddings)
        if load_texts:
            texts = []
            with gzip.open(text_path, "rt", encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line)
                    texts.append(record["text"])

        yield texts, embeddings
        idx += 1


def _test():
    base_path = "/mnt/tmp/dclm"

    dataset = load_hf_dataset(
        dataset_name="mlfoundations/dclm-baseline-1.0",
        embedder_name=DEFAULT_EMBEDDER,
        from_doc=0,
        to_doc=8_000_000,
        batch_size=32_768,
    )
    cache_dataset(dataset, base_path)
    pass


if __name__ == "__main__":
    _test()
