"""Thin wrapper around sentence-transformers so the rest of the code
never has to think about model loading / normalization."""

import numpy as np

_MODEL_CACHE = {}


def _get_model(model_name: str, device: str):
    key = (model_name, device)
    if key not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer
        print(f"Loading embedding model '{model_name}' on {device} ...")
        _MODEL_CACHE[key] = SentenceTransformer(model_name, device=device)
    return _MODEL_CACHE[key]


def embed_texts(texts, model_name: str, device: str = "cpu", batch_size: int = 32) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), dtype="float32")
    model = _get_model(model_name, device)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 20,
        convert_to_numpy=True,
        normalize_embeddings=True,  # so inner product == cosine similarity
    )
    return vectors.astype("float32")
