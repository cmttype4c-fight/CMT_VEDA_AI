from .embedder import embed_texts
from .vectorstore import VectorStore


class Retriever:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.store = VectorStore(cfg["paths"]["data_dir"])
        self.store.load()

    def retrieve(self, query: str):
        emb_cfg = self.cfg["embedding"]
        qvec = embed_texts(
            [query],
            model_name=emb_cfg["model_name"],
            device=emb_cfg["device"],
            batch_size=1,
        )[0]

        top_k = self.cfg["retrieval"]["top_k"]
        min_score = self.cfg["retrieval"].get("min_score", 0.0)

        results = self.store.search(qvec, top_k=top_k)
        results = [r for r in results if r["score"] >= min_score]
        return results
