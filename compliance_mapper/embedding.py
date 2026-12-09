"""Turn texts into vectors.

Two implementations of the same tiny interface:
- FakeEmbedder: deterministic, no download, used in tests and CI.
- BgeM3Embedder: the real BAAI/bge-m3 dense model (1024 dims) via sentence-transformers.
All vectors are L2-normalised, so cosine similarity is just a dot product.
"""

import hashlib
import re
from typing import Any, Protocol

import numpy as np

EMBED_DIM = 1024


class Embedder(Protocol):
    """Anything with embed(texts) -> array of shape (len(texts), dim), rows unit-length."""

    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Scale every row to length 1 (rows that are all zero stay zero)."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized: np.ndarray = matrix / norms
    return normalized


class FakeEmbedder:
    """Bag-of-words hashing embedder: same words -> similar vectors, no model needed.

    Each lower-cased word is hashed to one of `dim` buckets; a text's vector counts its
    words per bucket. Good enough to make "search finds the topic sharing words with the
    query" testable without downloading anything.
    """

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one normalised bag-of-words vector per text."""
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
                out[i, bucket] += 1.0
        return normalize_rows(out)


def pick_device() -> str:
    """Return 'mps' on Apple Silicon when PyTorch supports it, else 'cpu'."""
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


class BgeM3Embedder:
    """BAAI/bge-m3 dense embeddings, fp16 on MPS (half the memory), fp32 on CPU.

    The model is loaded once in __init__ and texts are encoded in small batches so an
    8 GB laptop does not run out of memory. The dtype is always set explicitly: a model
    folder saved in fp16 (step 6's fine-tuned models) would otherwise load as fp16 on CPU,
    because transformers takes the dtype from the model's config by default.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        batch_size: int = 16,
        max_seq_length: int = 512,
        device: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        """Load the model. local_files_only=True reads only the local Hugging Face cache
        and never contacts the Hub (the live service's base model); the scored scripts
        keep the default."""
        from sentence_transformers import SentenceTransformer

        self.device = device or pick_device()
        self.batch_size = batch_size
        self.model_name = model_name
        import torch

        dtype = torch.float16 if self.device == "mps" else torch.float32
        kwargs: dict[str, Any] = {
            "model_kwargs": {"torch_dtype": dtype},
            "local_files_only": local_files_only,
        }
        self.model = SentenceTransformer(model_name, device=self.device, **kwargs)
        self.model.max_seq_length = max_seq_length
        dim = self.model.get_embedding_dimension()
        if dim is None:
            raise ValueError(f"{model_name} does not report an embedding dimension")
        self.dim = int(dim)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Encode texts in batches and return unit-length float32 vectors."""
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > self.batch_size,
        )
        return np.asarray(vectors, dtype=np.float32)
