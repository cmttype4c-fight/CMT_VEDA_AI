"""
A very small FAISS wrapper: stores normalized vectors in an
IndexFlatIP (inner product == cosine similarity since vectors are
normalized) plus a parallel JSON file of chunk metadata.
"""

import json
import os
import numpy as np


class VectorStore:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.index_path = os.path.join(data_dir, "faiss.index")
        self.meta_path = os.path.join(data_dir, "metadata.json")
        self.index = None
        self.metadata = []  # list of dicts, position == faiss row id

    # ---------- building ----------

    def build(self, vectors: np.ndarray, metadata: list):
        import faiss
        assert vectors.shape[0] == len(metadata)
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        self.index = index
        self.metadata = metadata

    def save(self):
        import faiss
        os.makedirs(self.data_dir, exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    # ---------- loading ----------

    def load(self):
        import faiss
        if not (os.path.exists(self.index_path) and os.path.exists(self.meta_path)):
            raise FileNotFoundError(
                "No index found. Run ingest.py first to build the knowledge base."
            )
        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        return self

    def exists(self) -> bool:
        return os.path.exists(self.index_path) and os.path.exists(self.meta_path)

    # ---------- querying ----------

    def search(self, query_vector: np.ndarray, top_k: int = 6):
        if self.index is None:
            self.load()
        scores, ids = self.index.search(query_vector.reshape(1, -1), top_k)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            item = dict(self.metadata[idx])
            item["score"] = float(score)
            results.append(item)
        return results
